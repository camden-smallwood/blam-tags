//! Instances of meshes: structure, instanced geometry, sky, decals, water,
//! decorators. The games' fade rules are the engine's
//! (`blam_sim::visibility::visibility_collection`).

#[cfg(test)]
use blam_tags::math::real_math::BoundingSphere;
#[cfg(any(test, feature = "test-support"))]
use blam_tags::math::real_math::minus as sub;
use crate::render::render_mesh::MeshId;
#[cfg(any(test, feature = "test-support"))]
use blam_sim::decorators::decorator_draw::camera_fov_scale;
#[cfg(any(test, feature = "test-support"))]
use blam_sim::render::render_view::View;
use blam_sim::visibility::visibility_collection::FadeRange;
#[cfg(any(test, feature = "test-support"))]
use blam_sim::visibility::visibility_collection::{DistanceFade, collection_lod_scale, instance_lod_scale};
use crate::render::render_picking::Picked;

/// What picking names: the kind in the top four bits, the index below.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PickId(pub u32);

impl PickId {
    pub const NONE: PickId = PickId(0);
    const INDEX_BITS: u32 = 28;
    const INDEX_MASK: u32 = (1 << Self::INDEX_BITS) - 1;

    /// `kind` (1..=15) and `index` (below 2^28).
    pub const fn new(kind: u8, index: u32) -> PickId {
        PickId(((kind as u32) << Self::INDEX_BITS) | (index & Self::INDEX_MASK))
    }

    pub const fn instance(index: u32) -> PickId {
        Self::new(1, index)
    }

    pub const fn object(index: u32) -> PickId {
        Self::new(2, index)
    }

    /// The kind of [`Self::effect`]: no drawable of any game's takes it.
    const EFFECT_KIND: u8 = 8;

    /// An effect of the object `created`, its `Level::objects` index. It
    /// selects nothing, but stops drawing with its object.
    pub const fn effect(created: u32) -> PickId {
        Self::new(Self::EFFECT_KIND, created)
    }

    pub fn decode(self) -> Picked {
        const EFFECT: u32 = PickId::EFFECT_KIND as u32;
        let index = self.0 & Self::INDEX_MASK;
        match self.0 >> Self::INDEX_BITS {
            0 => Picked::Nothing,
            1 => Picked::Instance(index),
            2 => Picked::Object(index),
            EFFECT => Picked::Effect(index),
            kind => Picked::Other(kind as u8, index),
        }
    }
}

/// What kind of drawable an instance is, for stage selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct DrawableTags(pub u32);

impl DrawableTags {
    pub const STRUCTURE: DrawableTags = DrawableTags(1 << 0);
    pub const INSTANCE: DrawableTags = DrawableTags(1 << 1);
    pub const SKY: DrawableTags = DrawableTags(1 << 2);
    pub const OBJECT: DrawableTags = DrawableTags(1 << 3);
    pub const DECAL: DrawableTags = DrawableTags(1 << 4);
    pub const WATER: DrawableTags = DrawableTags(1 << 5);
    pub const DECORATOR: DrawableTags = DrawableTags(1 << 6);
    /// Decals drawn after static lighting (`halo3_decal_post_lighting`),
    /// apart from those [`Self::DECAL`] draws into the albedo (B-8).
    pub const DECAL_LIT: DrawableTags = DrawableTags(1 << 7);
    /// Patchy fog's sheets, drawn in the transparents' sort (B-8).
    pub const PATCHY_FOG: DrawableTags = DrawableTags(1 << 8);
    /// Caster mirrors, drawn only by shadow-generate stages (B-7). A rig bit.
    pub const SHADOW_CASTER: DrawableTags = DrawableTags(1 << 9);
    /// Shadow boxes, drawn only by shadow-apply stages (B-7). A rig bit.
    pub const SHADOW_VOLUME: DrawableTags = DrawableTags(1 << 10);
    /// Expensive lights' volumes (B-7). A rig bit.
    pub const LIGHT_VOLUME: DrawableTags = DrawableTags(1 << 11);
    /// Flare quads (B-7). A rig bit.
    pub const FLARE: DrawableTags = DrawableTags(1 << 12);
    /// Halo 3's bump-modulating post-albedo decals' second draw (B-8).
    /// It was `1 << 9` beside the caster mirrors' `1 << 9`, so the decal
    /// bump stage gathered every mirror; every bit is named here now.
    pub const DECAL_BUMP: DrawableTags = DrawableTags(1 << 13);
    /// Halo 4's shadow apply boxes: only the apply stage selects it
    /// (`games/halo4/shadows.rs`, with [`Self::SHADOW_VOLUME`]).
    pub const H4_SHADOW_BOX: DrawableTags = DrawableTags(1 << 14);
    /// Halo 4's object shadow mirrors: only the generate stage selects it
    /// (`games/halo4/shadows.rs`, with [`Self::SHADOW_CASTER`]).
    pub const H4_SHADOW_MIRROR: DrawableTags = DrawableTags(1 << 15);
    /// Particle quads (FX): effect scenery, weather and flock particles.
    pub const PARTICLES: DrawableTags = DrawableTags(1 << 16);
    /// The plain look's model batches (`stages/plain_object.rs`).
    pub const PLAIN_MODEL: DrawableTags = DrawableTags(1 << 17);
    /// Halo CE's detail objects: drawn only by their own stage
    /// (`games/halo_ce/detail_objects.rs`).
    pub const CE_DETAIL_OBJECT: DrawableTags = DrawableTags(1 << 18);
    /// The plain look's collision and physics batches drawn over the model.
    pub const PLAIN_OVERLAY: DrawableTags = DrawableTags(1 << 19);
    /// A full-screen quad a game's frame draws in its own stage (Halo 2's
    /// fog, bloom and gamma passes: H2-B; Halo CE's fog screen).
    pub const SCREEN: DrawableTags = DrawableTags(1 << 20);
    /// Reach and Halo 4 imposters: only the imposter stage selects it
    /// (`games/reach/imposters.rs`, with [`Self::SHADOW_VOLUME`]).
    pub const IMPOSTER: DrawableTags = DrawableTags(1 << 21);
    /// The plain look's hovered material (the Material Editor's highlight).
    pub const PLAIN_HIGHLIGHT: DrawableTags = DrawableTags(1 << 22);
    /// Halo 4's forward-lit duplicates: only the forward stage selects it
    /// (`games/halo4/forward_lights.rs`, with [`Self::SHADOW_VOLUME`]).
    pub const H4_FORWARD_LIGHT: DrawableTags = DrawableTags(1 << 23);
    /// Halo 4's light shadow mirrors: only the light shadow generate stage
    /// selects it (`games/halo4/light_shadows.rs`, with [`Self::SHADOW_CASTER`]).
    pub const H4_LIGHT_SHADOW_MIRROR: DrawableTags = DrawableTags(1 << 24);
    /// Halo 4 object view: the object lights' quad (`games/halo4/object_lights.rs`).
    pub const H4_OBJECT_LIGHTS: DrawableTags = DrawableTags(1 << 25);
    /// Halo 4 object view: the bloom curve quad (`games/halo4/object_bloom.rs`).
    pub const H4_BLOOM_CURVE: DrawableTags = DrawableTags(1 << 26);
    /// Halo 4 object view: the self shadow's depth mirror, drawn only by the
    /// generate stage (`games/halo4/object_shadow.rs`). It was `1 << 27`
    /// beside the plain grid's `1 << 27`.
    pub const H4_SELF_SHADOW_MIRROR: DrawableTags = DrawableTags(1 << 27);
    /// Halo 4 object view: the self shadow apply's quad.
    pub const H4_SELF_SHADOW_APPLY: DrawableTags = DrawableTags(1 << 28);
    /// Halo 4 object view: the camo's mirror of the object (`games/halo4/object_camo.rs`).
    pub const H4_CAMO: DrawableTags = DrawableTags(1 << 29);
    /// The object view's shield mesh: Halo 4's (`games/halo4/object_shield.rs`)
    /// and Reach's (`games/reach/object_shield.rs`) share it.
    pub const SHIELD: DrawableTags = DrawableTags(1 << 30);
    /// The plain look's ground grid (`stages/plain_object.rs`).
    pub const PLAIN_GRID: DrawableTags = DrawableTags(1 << 31);
    /// What a level's rig adds only for its own stages: never drawn by the
    /// frame's stages, never picked.
    pub const RIG: DrawableTags =
        Self::SHADOW_CASTER.union(Self::SHADOW_VOLUME).union(Self::LIGHT_VOLUME).union(Self::FLARE);
    pub const ALL: DrawableTags = DrawableTags(u32::MAX);
    /// Every bit, named: the test keeps them apart, and every bit of the
    /// `u32` is taken (a new tag widens `DrawableTags` to `u64` first).
    #[cfg(any(test, feature = "test-support"))]
    pub const NAMED: [DrawableTags; 32] = [
        Self::STRUCTURE,
        Self::INSTANCE,
        Self::SKY,
        Self::OBJECT,
        Self::DECAL,
        Self::WATER,
        Self::DECORATOR,
        Self::DECAL_LIT,
        Self::PATCHY_FOG,
        Self::SHADOW_CASTER,
        Self::SHADOW_VOLUME,
        Self::LIGHT_VOLUME,
        Self::FLARE,
        Self::DECAL_BUMP,
        Self::H4_SHADOW_BOX,
        Self::H4_SHADOW_MIRROR,
        Self::PARTICLES,
        Self::PLAIN_MODEL,
        Self::CE_DETAIL_OBJECT,
        Self::PLAIN_OVERLAY,
        Self::SCREEN,
        Self::IMPOSTER,
        Self::PLAIN_HIGHLIGHT,
        Self::H4_FORWARD_LIGHT,
        Self::H4_LIGHT_SHADOW_MIRROR,
        Self::H4_OBJECT_LIGHTS,
        Self::H4_BLOOM_CURVE,
        Self::H4_SELF_SHADOW_MIRROR,
        Self::H4_SELF_SHADOW_APPLY,
        Self::H4_CAMO,
        Self::SHIELD,
        Self::PLAIN_GRID,
    ];

    pub const fn union(self, other: DrawableTags) -> DrawableTags {
        DrawableTags(self.0 | other.0)
    }

    pub const fn intersects(self, other: DrawableTags) -> bool {
        self.0 & other.0 != 0
    }
}

/// How an instance is lit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum InstanceLighting {
    #[default]
    None,
    PerPixel { bsp: u8 },
    PerVertex { bsp: u8, offset: u32 },
    Probe(u32),
    Prt,
}

/// One placed mesh.
#[derive(Debug, Clone)]
pub struct Instance {
    pub mesh: MeshId,
    /// A 4x3 matrix, column major (see `blam_tags::math::matrix_math`).
    pub transform: [f32; 12],
    pub lighting: InstanceLighting,
    pub cubemap: Option<u16>,
    pub fade: FadeRange,
    /// BSP and cluster.
    pub cluster: Option<(u8, u16)>,
    pub tags: DrawableTags,
    pub pick: PickId,
}

/// Test support: every jump of an instance's fade of at least `jump`
/// between consecutive views of a camera path, `(instance, step, before,
/// after)` (the camera-path pop reproduction). Instances without a rule are
/// skipped.
#[cfg(any(test, feature = "test-support"))]
pub fn path_pops(scene: &crate::render::render_scene::Scene, views: &[View], jump: f32) -> Vec<(u32, usize, f32, f32)> {
    let mut out = Vec::new();
    for (index, instance) in scene.instances.iter().enumerate() {
        if instance.fade == FadeRange::default() {
            continue;
        }
        let Some(sphere) = crate::render::render_visibility::instance_sphere(scene, index as u32) else { continue };
        let mut before: Option<f32> = None;
        for (step, view) in views.iter().enumerate() {
            let alpha = instance.fade.alpha(view, &sphere);
            if let Some(last) = before
                && (alpha - last).abs() >= jump
            {
                out.push((index as u32, step, last, alpha));
            }
            before = Some(alpha);
        }
    }
    out
}

/// Test support: the width (world units along the view's distance) over
/// which `fade`'s distance rule goes from whole to gone for `view`; `None`
/// for the pixel rule or none.
#[cfg(any(test, feature = "test-support"))]
pub fn fade_band(fade: &FadeRange, view: &View) -> Option<f32> {
    let lod = collection_lod_scale(view);
    match fade.distance? {
        DistanceFade::Transition { complete, lod: m } => Some((0.15 * complete * m.map_or(1.0, |m| instance_lod_scale(view, m))).min(3.0)),
        DistanceFade::Linear { begin, disappear } | DistanceFade::LinearFrom { begin, disappear, .. } => Some(disappear - begin),
        DistanceFade::CenterLod { begin, disappear } => Some((disappear - begin) / camera_fov_scale(view)),
        DistanceFade::ObjectLod { begin, disappear, .. } | DistanceFade::ObjectDetail { begin, disappear, .. } | DistanceFade::ObjectImposter { begin, disappear, .. } | DistanceFade::ObjectInstances { begin, disappear, .. } | DistanceFade::SphereLod { begin, disappear } => Some((disappear - begin) / lod),
        DistanceFade::Halo3Decorator { .. } => Some(0.0),
    }
}

/// Test support: a straight camera path of `steps` views from `from` to
/// `to`, looking along it, `fov_y` tall at `size`.
#[cfg(any(test, feature = "test-support"))]
pub fn straight_path(from: [f32; 3], to: [f32; 3], steps: usize, fov_y: f32, size: [u32; 2]) -> Vec<View> {
    let d = sub(to, from);
    let yaw = d[1].atan2(d[0]);
    (0..=steps)
        .map(|k| {
            let t = k as f32 / steps.max(1) as f32;
            let p = [from[0] + d[0] * t, from[1] + d[1] * t, from[2] + d[2] * t];
            blam_sim::camera::flying_camera::FlyingCamera {
                position: blam_tags::math::RealPoint3d { x: p[0], y: p[1], z: p[2] },
                yaw,
                pitch: 0.0,
                fov_y,
                speed: 1.0,
            }
            .view(size)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::visibility::visibility_collection::COLLECTION_FOV_DIVISOR;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::RealPoint3d;

    /// Every named tag is one bit and no two share it (the decal bump bit
    /// once sat on the caster mirrors'); the rig's set holds only the rig's.
    #[test]
    fn drawable_tag_bits_are_apart() {
        let mut seen = 0u32;
        for tag in DrawableTags::NAMED {
            assert_eq!(tag.0.count_ones(), 1, "{tag:?}");
            assert_eq!(seen & tag.0, 0, "{tag:?} shares a bit");
            seen |= tag.0;
        }
        assert_eq!(seen, u32::MAX, "every bit is named");
        assert!(!DrawableTags::PLAIN_GRID.intersects(DrawableTags::H4_SELF_SHADOW_MIRROR), "the grid once drew the self shadow's mirror");
        assert!(!DrawableTags::RIG.intersects(DrawableTags::DECAL_BUMP.union(DrawableTags::OBJECT).union(DrawableTags::STRUCTURE)));
        assert!(DrawableTags::RIG.intersects(DrawableTags::FLARE));
    }

    #[test]
    fn drawable_tags_are_distinct_bits() {
        let tags = [
            DrawableTags::STRUCTURE,
            DrawableTags::INSTANCE,
            DrawableTags::SKY,
            DrawableTags::OBJECT,
            DrawableTags::DECAL,
            DrawableTags::WATER,
            DrawableTags::DECORATOR,
            DrawableTags::DECAL_LIT,
            DrawableTags::PATCHY_FOG,
        ];
        for (i, a) in tags.iter().enumerate() {
            assert_eq!(a.0.count_ones(), 1);
            for b in &tags[i + 1..] {
                assert!(!a.intersects(*b), "{a:?} and {b:?} share a bit");
            }
        }
        // B-8's values (`games/halo3/transparents.rs`).
        assert_eq!((DrawableTags::DECAL_LIT.0, DrawableTags::PATCHY_FOG.0), (1 << 7, 1 << 8));
    }

    /// A 720-pixel-high view at the origin looking down +x, 90° vertical.
    fn view() -> View {
        let camera = FlyingCamera {
            position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            yaw: 0.0,
            pitch: 0.0,
            fov_y: std::f32::consts::FRAC_PI_2,
            speed: 1.0,
        };
        camera.view([1280, 720])
    }

    /// The pop detector: an instance cut at 10 wu (begin = disappear) jumps
    /// 1 → 0 on a path walking past it in 0.25 wu steps; the transition
    /// rule's 1.5 wu band (0.15 · 10) over the same path never jumps more
    /// than 0.25/1.5.
    #[test]
    fn the_path_detector_finds_a_cut_and_not_a_band() {
        use blam_tags::math::real_math::Aabb;
        use crate::render::render_mesh::MeshDesc;
        use crate::render::render_mesh::MeshEntry;
        use crate::render::render_mesh::MeshId;
        use crate::render::render_scene::Scene;
        let mut scene = Scene::default();
        let bounds = Aabb { min: [-1.0; 3], max: [1.0; 3] };
        let desc = MeshDesc { layout: Default::default(), vertices: std::sync::Arc::from(Vec::new()), indices: std::sync::Arc::from(Vec::new()), parts: Vec::new(), streams: Vec::new(), bounds };
        scene.meshes.push(MeshEntry { desc });
        let at = |fade: FadeRange| Instance {
            mesh: MeshId(0),
            transform: blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade,
            cluster: None,
            tags: DrawableTags::INSTANCE,
            pick: PickId::NONE,
        };
        scene.instances.push(at(FadeRange { distance: Some(DistanceFade::Linear { begin: 10.0, disappear: 10.0001 }), ..FadeRange::default() }));
        scene.instances.push(at(FadeRange::transition(10.0)));
        let views = straight_path([-2.0, 0.0, 0.0], [-20.0, 0.0, 0.0], 72, 1.0, [640, 360]);
        let pops = path_pops(&scene, &views, 0.5);
        assert_eq!(pops.len(), 1, "{pops:?}");
        assert_eq!(pops[0].0, 0, "the cut pops, the band does not");
    }

    #[test]
    fn pick_ids_round_trip() {
        assert_eq!(PickId::instance(12345).decode(), Picked::Instance(12345));
        assert_eq!(PickId::object(7).decode(), Picked::Object(7));
        assert_eq!(PickId::NONE.decode(), Picked::Nothing);
        assert_eq!(PickId::effect(7).decode(), Picked::Effect(7));
        assert_eq!(PickId::new(9, 3).decode(), Picked::Other(9, 3));
    }

    #[test]
    fn halo3_instance_fade_takes_the_engine_overrides_in_order() {
        let defaults = FadeRange::halo3_instance((0, 0), (0, 0));
        assert_eq!((defaults.start_px, defaults.end_px), (36.0, 30.0));
        // The BSP's default needs start strictly above end.
        assert_eq!(FadeRange::halo3_instance((0, 0), (20, 20)).start_px, 36.0);
        assert_eq!(FadeRange::halo3_instance((0, 0), (50, 20)).start_px, 50.0);
        // The instance's own allows start == end, and wins over the BSP.
        let own = FadeRange::halo3_instance((15, 15), (50, 20));
        assert_eq!((own.start_px, own.end_px), (15.0, 15.0));
    }

    #[test]
    fn pixel_fade_follows_projected_size() {
        let view = view();
        // At 90° and 720 pixels, world_to_screen_size_y = 360: a sphere of
        // radius r at distance z covers 720·r/z pixels.
        let at = |z: f32, r: f32| BoundingSphere { center: [z, 0.0, 0.0], radius: r };
        let fade = FadeRange::halo3_instance((0, 0), (0, 0));
        assert!((view.sphere_pixels(&at(100.0, 5.0)) - 36.0).abs() < 1e-3);
        assert_eq!(fade.alpha(&view, &at(100.0, 5.0)), 1.0);
        // 33 pixels: half way between 30 and 36.
        assert!((fade.alpha(&view, &at(100.0, 33.0 / 7.2)) - 0.5).abs() < 0.17);
        assert_eq!(fade.alpha(&view, &at(1000.0, 5.0)), 0.0, "3.6 pixels is gone");
        // Whole pixels: 35.9 truncates to 35, alpha 5/6.
        let a = fade.alpha(&view, &at(100.0, 35.9 / 7.2));
        assert!((a - 5.0 / 6.0).abs() < 1e-4, "{a}");
        // A step when start == end.
        let step = FadeRange::halo3_instance((20, 20), (0, 0));
        assert_eq!(step.alpha(&view, &at(100.0, 19.0 / 7.2)), 0.0);
        assert_eq!(step.alpha(&view, &at(100.0, 20.5 / 7.2)), 1.0);
        assert_eq!(FadeRange::default().alpha(&view, &at(1e6, 0.001)), 1.0, "no rule, no fade");
    }

    #[test]
    fn distance_fades_follow_the_engine_formulas() {
        let view = view();
        let at = |d: f32| BoundingSphere { center: [d, 0.0, 0.0], radius: 1.0 };
        // Reach: complete 100, band min(15, 3) = 3.
        let reach = FadeRange::transition(100.0);
        assert_eq!(reach.alpha(&view, &at(90.0)), 1.0);
        assert!((reach.alpha(&view, &at(98.5)) - 0.5).abs() < 1e-3);
        assert_eq!(reach.alpha(&view, &at(100.0)), 0.0);
        // A short transition: band 0.15·10 = 1.5.
        assert!((FadeRange::transition(10.0).alpha(&view, &at(9.25)) - 0.5).abs() < 1e-3);
        // MCC's per-view LOD: a 90° view has collection LOD (π/2)/0.86, so
        // Reach's modifier 3 scales 100 by 3·0.86/(π/2) ≈ 1.643: the
        // instance is whole at 160 and gone only past 164.3. The control:
        // unscaled it is gone from 100.
        let scaled = FadeRange::transition_lod(100.0, 3.0);
        let s = 3.0 * COLLECTION_FOV_DIVISOR / std::f32::consts::FRAC_PI_2;
        assert!((instance_lod_scale(&view, 3.0) - s).abs() < 1e-4);
        assert_eq!(scaled.alpha(&view, &at(160.0)), 1.0);
        assert!((scaled.alpha(&view, &at(100.0 * s - 1.5)) - 0.5).abs() < 1e-3, "band min(0.15·164, 3) = 3");
        assert_eq!(scaled.alpha(&view, &at(100.0 * s + 0.01)), 0.0);
        assert_eq!(reach.alpha(&view, &at(160.0)), 0.0, "control: unscaled");
        // A 1.0 modifier at a narrower view (60°) reaches farther: LOD below 1.
        let narrow = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_3, speed: 1.0 }.view([1280, 720]);
        assert!((collection_lod_scale(&narrow) - std::f32::consts::FRAC_PI_3 / 0.86).abs() < 1e-4);
        // Halo 3 object: warthog 120 / 130, by the camera's field of view.
        let warthog = FadeRange::halo3_object(120.0, 130.0);
        let lod = |d: f32| at(d / camera_fov_scale(&view));
        assert_eq!(warthog.alpha(&view, &lod(110.0)), 1.0);
        assert!((warthog.alpha(&view, &lod(125.0)) - 0.5).abs() < 1e-4);
        assert_eq!(warthog.alpha(&view, &lod(130.01)), 0.0);
        assert!((fade_band(&warthog, &view).unwrap() - 10.0 / camera_fov_scale(&view)).abs() < 1e-4);
        // A crate with 0 / 0 fades by size instead.
        let crate_fade = FadeRange::halo3_object(0.0, 0.0);
        assert_eq!(crate_fade.distance, None);
        assert_eq!((crate_fade.start_px, crate_fade.end_px), (36.0, 30.0));
    }
}
