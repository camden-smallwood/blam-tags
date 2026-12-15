//! What every kind of thing an object carries shares: the region it shows
//! under, how it is renamed when the object it hangs on is brought into
//! another's preview, and how Reach and Halo 4 read an object's attachments.

use crate::models::models::LoadedRenderModel;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::objects::cloth::ClothGame;
use crate::objects::object_markers::MarkerFrame;
use crate::tag_files::object_load::load_cx::LoadCx;
use crate::tag_files::tag_loader::TagLoader;
use std::borrow::Borrow;
use std::sync::Arc;

/// A light, flare, volume, strip, particle system or the like that hangs on
/// an object.
pub trait Attached: Sized {
    /// The region and permutation it shows only under, if any.
    fn only_under(&self) -> Option<&(String, String)>;

    /// Renamed for the object `name` brings: its region as `merge_attached`
    /// renames it, and, unless the kind keeps its function, an effect event's
    /// function handed to the owner that plays it.
    fn on_attached(self, name: &str) -> Self;
}

/// `only_under`'s region as `merge_attached` renames the regions of what
/// `name` brings.
pub fn rename_region(
    only_under: &mut Option<(String, String)>,
    name: &str,
) {
    if let Some((region, _)) = only_under {
        *region = format!("{name}: {region}");
    }
}

/// One entry of an object's `attachments` block, as Reach and Halo 4 read it.
pub struct ObjectAttachment {
    pub group: u32,
    pub path: String,
    /// The marker it hangs on; none is the object's root.
    pub marker: String,
    pub scale_by: String,
    pub secondary_by: String,
    /// The tag's first option is none; the change colour channels follow.
    pub change_color: Option<usize>,
    /// `force always on`. In Reach and Halo 4 it decides only whether the
    /// attachment's light or effect is created while its primary scale is
    /// off (`attachments_update`); a forced effect still stops
    /// (`effect_update_object`) and a forced light still goes dark
    /// (`light_update_state`, `light_update_active_status`) at scale 0. No
    /// still preview draws differently for it, so only tests read it.
    #[cfg(any(test, feature = "test-support"))]
    pub force_on: bool,
}

/// Each entry of `object`'s `attachments` block (found where its object
/// definition holds it) that names a tag: the tag's group and path, and the
/// entry, for what else a reader wants of it. An entry with no type or an
/// empty path is skipped, as every reader skips it.
pub fn attachment_refs(
    object: &blam_tags::TagFile,
) -> impl Iterator<Item = (u32, String, blam_tags::TagStruct<'_>)> {
    use crate::tag_files::tag_fields::{elements, object_block};
    object_block(object, "attachments")
        .map(|block| elements(block, "attachments"))
        .unwrap_or_default()
        .into_iter()
        .filter_map(|attachment| {
            let (group, path) = attachment.read_tag_ref_with_group("type")?;
            (!path.is_empty()).then_some((group, path, attachment))
        })
}

/// [`attachment_refs`] of one `group`: each one's path and entry.
pub fn attachments_of(
    object: &blam_tags::TagFile,
    group: u32,
) -> impl Iterator<Item = (String, blam_tags::TagStruct<'_>)> {
    attachment_refs(object)
        .filter(move |(found, ..)| *found == group)
        .map(|(_, path, attachment)| (path, attachment))
}

/// `object`'s attachments whose type is one of `groups`, with a path, as
/// Reach and Halo 4 read them. Halo 3 and earlier read theirs differently
/// (no root default, the change colour as stored) and keep their own scans.
pub fn object_attachments(
    object: &blam_tags::TagFile,
    groups: &[u32],
) -> Vec<ObjectAttachment> {
    use crate::tag_files::tag_fields::function_slot_of;
    use crate::effects::effects::marker_name;
    attachment_refs(object)
        .filter_map(|(group, path, attachment)| {
            if !groups.contains(&group) {
                return None;
            }
            let marker = marker_name(attachment, "marker");
            Some(ObjectAttachment {
                group,
                path,
                marker: if marker.is_empty() {
                    "root".to_owned()
                } else {
                    marker
                },
                scale_by: attachment
                    .read_string_id("primary scale")
                    .unwrap_or_default(),
                secondary_by: attachment
                    .read_string_id("secondary scale")
                    .unwrap_or_default(),
                change_color: function_slot_of(attachment, "change color"),
                #[cfg(any(test, feature = "test-support"))]
                force_on: crate::tag_files::tag_fields::has_flag(attachment, "flags", "force always on"),
            })
        })
        .collect()
}

/// Where one attachment hangs: a marker's frame and node, and the region it
/// shows only under.
pub struct Placement {
    pub place: crate::objects::object_markers::MarkerFrame,
    pub node: usize,
    pub only_under: Option<(String, String)>,
}

/// An attachment on `name`, placed at each of its markers as `part_markers`
/// finds them (`root` the object's origin when it has no marker of the
/// name), each framed by `frame`.
pub fn placed_at_markers(
    markers: &[crate::models::render_model_markers::RenderModelPreviewMarker],
    name: &str,
    frame: &impl Fn(&crate::models::render_model_markers::RenderModelPreviewMarker) -> (
        crate::objects::object_markers::MarkerFrame,
        usize,
    ),
) -> Vec<Placement> {
    crate::effects::effects::part_markers(markers, name, false)
        .into_iter()
        .map(|marker| {
            let (place, node) = frame(&marker);
            Placement {
                place,
                node,
                only_under: marker.only_under,
            }
        })
        .collect()
}

/// What each attached tag read to, by path, so an object that attaches one
/// tag at several markers (or several times) reads it once: Halo 4's and
/// Reach's lights, cheap lights and lens flares.
pub struct MemoByPath<T>(std::collections::HashMap<String, T>);

impl<T> Default for MemoByPath<T> {
    fn default() -> Self {
        Self(std::collections::HashMap::new())
    }
}

impl<T: Clone> MemoByPath<T> {
    /// What `path` read to, by `read` the first time it is asked for.
    pub fn get_or_read(
        &mut self,
        path: &str,
        read: impl FnOnce(&str) -> T,
    ) -> T {
        if let Some(known) = self.0.get(path) {
            return known.clone();
        }
        let read = read(path);
        self.0.insert(path.to_owned(), read.clone());
        read
    }
}

/// How a game reads its attached lights: a `light` tag (none when it cannot
/// be read), whether that tag is first-person only, a `cheap_light` tag, and
/// each placed at one marker of its attachment.
pub struct AttachedLightReaders<ReadLight, FirstPerson, ReadCheap, PlaceLight, PlaceCheap> {
    pub read_light: ReadLight,
    pub first_person_only: FirstPerson,
    pub read_cheap: ReadCheap,
    pub place_light: PlaceLight,
    pub place_cheap: PlaceCheap,
}

/// An object's attached `light`s and `cheap_light`s, as Reach and Halo 4
/// read them (`light_new_attached`): each tag read once by path, every
/// marker of its attachment's name given one, and a first-person-only light
/// left out of a third-person view.
pub fn read_attached_lights<Tag, Light, Cheap: Clone>(
    object: &blam_tags::TagFile,
    markers: &[crate::models::render_model_markers::RenderModelPreviewMarker],
    frame: &impl Fn(&crate::models::render_model_markers::RenderModelPreviewMarker) -> (
        crate::objects::object_markers::MarkerFrame,
        usize,
    ),
    readers: AttachedLightReaders<
        impl Fn(&str) -> Option<Tag>,
        impl Fn(&Tag) -> bool,
        impl Fn(&str) -> Option<Cheap>,
        impl FnMut(&ObjectAttachment, Placement, &std::sync::Arc<Tag>) -> Light,
        impl FnMut(&ObjectAttachment, Placement, &Cheap) -> Cheap,
    >,
) -> (Vec<Light>, Vec<Cheap>) {
    let AttachedLightReaders {
        read_light,
        first_person_only,
        read_cheap,
        mut place_light,
        mut place_cheap,
    } = readers;
    let (mut lights, mut cheap) = (Vec::new(), Vec::new());
    let light_group = u32::from_be_bytes(*b"ligh");
    let cheap_group = u32::from_be_bytes(*b"gldf");
    let mut light_tags: MemoByPath<Option<std::sync::Arc<Tag>>> = MemoByPath::default();
    let mut cheap_lights: MemoByPath<Option<Cheap>> = MemoByPath::default();
    for attachment in object_attachments(object, &[light_group, cheap_group]) {
        if attachment.group == light_group {
            let tag = light_tags.get_or_read(&attachment.path, |path| read_light(path).map(std::sync::Arc::new));
            let Some(tag) = tag.filter(|tag| !first_person_only(tag)) else {
                continue;
            };
            for placement in placed_at_markers(markers, &attachment.marker, frame) {
                lights.push(place_light(&attachment, placement, &tag));
            }
        } else if let Some(read) = cheap_lights.get_or_read(&attachment.path, &read_cheap) {
            for placement in placed_at_markers(markers, &attachment.marker, frame) {
                cheap.push(place_cheap(&attachment, placement, &read));
            }
        }
    }
    (lights, cheap)
}

/// What an attached object brings, renamed after it when it has a name, so
/// its owner's panel can tell its effects apart.
pub fn named<T: Attached>(
    found: impl IntoIterator<Item = T>,
    name: Option<&str>,
) -> impl Iterator<Item = T> {
    found.into_iter().map(move |at| match name {
        Some(name) => at.on_attached(name),
        None => at,
    })
}

/// [`Attached`] for kinds with `only_under`, `scale_by` and `object` fields,
/// written where the fields are visible. `keeps function:` is for kinds whose
/// function stays with the object they are on.
#[macro_export]
macro_rules! attached {
    (keeps function: $($kind:ty),+ $(,)?) => {
        $(impl $crate::objects::object_attachments::Attached for $kind {
            fn only_under(&self) -> Option<&(String, String)> {
                self.only_under.as_ref()
            }

            fn on_attached(mut self, name: &str) -> Self {
                $crate::objects::object_attachments::rename_region(&mut self.only_under, name);
                self
            }
        })+
    };
    ($($kind:ty),+ $(,)?) => {
        $(impl $crate::objects::object_attachments::Attached for $kind {
            fn only_under(&self) -> Option<&(String, String)> {
                self.only_under.as_ref()
            }

            fn on_attached(mut self, name: &str) -> Self {
                $crate::effects::effects::adopt_event_function(
                    name,
                    &mut self.scale_by,
                    &mut self.object,
                );
                $crate::objects::object_attachments::rename_region(&mut self.only_under, name);
                self
            }
        })+
    };
}
pub use crate::attached;



// What the gen3 games' attached-feature readers share: the skeleton every one
// opens with and the effect reads Halo 3, ODST and Reach make alike (Halo 4
// with them for light volumes). What only one game reads, and the order each
// reads in, stays in that game's own reader. Each takes the reader the host
// reads through, which lends the load's `TagLoader`.

/// Without Game Shaders an object brings its cloth alone
/// ([`TagLoader::game_shaders`]): reads it, as `game` hangs it about `center`,
/// and says so, for the reader to stop there.
pub fn cloth_alone<F, R>(
    cx: &LoadCx<'_, F, R>,
    preview: &mut LoadedRenderModel,
    game: ClothGame,
    center: [f32; 3],
) -> bool
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: Borrow<TagLoader> + ?Sized,
{
    let reader: &TagLoader = cx.reader.borrow();
    if reader.game_shaders() {
        return false;
    }
    crate::objects::cloth::read_cloth(cx, preview, game, center);
    true
}

/// An object's particle systems, renamed after it when it is attached, then
/// its own strips, then the strips its particles carry, as Halo 3, ODST and
/// Reach add them. The game keeps no list order between the two kinds -- the
/// transparency renderer sorts contrails by layer and depth (Ares
/// `render_transparents.cpp` 582-680), and the sprite pass sorts them by
/// layered distance, stably -- so the order here only settles exact ties, and
/// it is creation order: an object's own contrails are made with its
/// attachments, a carried one only once a particle has spawned (WP16b-06).
pub fn read_gen3_particles_and_strips<F, R>(cx: &LoadCx<'_, F, R>, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: Borrow<TagLoader> + ?Sized,
{
    let LoadCx { reader, object, owner, markers, frame, name } = *cx;
    let reader: &TagLoader = reader.borrow();
    let particles = crate::effects::particles::read_particles(reader, object, owner, markers, frame);
    let particles: Vec<_> = named(particles, name).map(Arc::new).collect();
    let carried = crate::effects::particles::carried_strips(&particles);
    preview.particles.extend(particles);
    let strips = crate::effects::strips::read_h3_strips(reader, object, owner, markers, frame);
    preview.gen3.strips.extend(named(strips, name).map(Arc::new));
    preview.gen3.strips.extend(carried);
}

/// An object's light volumes, read alike by Halo 3, ODST, Reach and Halo 4.
pub fn read_gen3_light_volumes<F, R>(cx: &LoadCx<'_, F, R>, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: Borrow<TagLoader> + ?Sized,
{
    let LoadCx { reader, object, owner, markers, frame, .. } = *cx;
    let volumes =
        crate::effects::light_volumes::read_h3_light_volumes(reader.borrow(), object, owner, markers, frame);
    preview.gen3.light_volumes.extend(cx.named(volumes));
}

/// An attached object's screen effects, and the materials their shaders
/// draw with ([`add_screen_shader_materials`](crate::effects::screen_effect::add_screen_shader_materials)).
pub fn read_gen3_screen_effects<F, R>(cx: &LoadCx<'_, F, R>, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: Borrow<TagLoader> + ?Sized,
{
    let LoadCx { reader, object, owner, markers, frame, .. } = *cx;
    let screens =
        crate::effects::screen_effect::read_h3_screen_effects(reader.borrow(), object, owner, markers, frame);
    preview.gen3.screen_effects.extend(screens);
    crate::effects::screen_effect::add_screen_shader_materials(preview);
}

/// What hangs on a Halo 3 or ODST object attached to another, or on the one
/// opened (`name` none; [`read_h3_object_features`](crate::objects::objects::read_h3_object_features)
/// adds what is only its own): its shield impact, lights, flares, light
/// volumes, ripples, particle systems and the strips they carry, cloth,
/// antennas and screen effects, at `markers` as `frame` places them.
pub fn read_h3_attached_features<F, R>(cx: &LoadCx<'_, F, R>, preview: &mut LoadedRenderModel)
where
    F: Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    R: Borrow<TagLoader> + ?Sized,
{
    let LoadCx { reader, object, owner, markers, frame, name } = *cx;
    let reader: &TagLoader = reader.borrow();
    if cloth_alone(cx, preview, ClothGame::Halo3, [0.0; 3]) {
        return;
    }

    // Its own shield impact, by its own type and model (WP16-a-S3-03).
    let model = crate::tag_files::tag_fields::object_reference(object, "model")
        .and_then(|path| reader.load(&path, "model", *b"hlmt").ok());
    let settings = model
        .as_ref()
        .and_then(|model| model.root().read_tag_ref_path("shield impact parameter override"))
        .filter(|path| !path.is_empty())
        .and_then(|path| crate::render::render_shield_reach::read_shield_settings(reader, &path));
    preview.h3.object_shields.push(crate::render_methods::render_method_types::Gen3ObjectShield::read(
        owner,
        object.header.group_tag.to_be_bytes(),
        model.as_ref().map(|model| model.root()),
        settings,
        crate::render_methods::render_method_types::Gen3BoundSphere::read(object, frame),
    ));

    let lights = crate::objects::object_lights_halo3::read_h3_lights(reader, object, owner, markers, frame);
    let flares = crate::effects::lens_flares_gen3::read_h3_flares(reader, object, owner, markers, frame);
    read_gen3_light_volumes(cx, preview);
    preview.gen3.ripples.extend(crate::effects::ripples::read_h3_ripples(reader, object, markers, frame));
    read_gen3_particles_and_strips(cx, preview);
    crate::objects::cloth::read_cloth(cx, preview, ClothGame::Halo3, [0.0; 3]);
    // `object_create_attachments` makes every object but a projectile its
    // own widgets (`widgets_new`, Ares `widgets.cpp` 280), and
    // `submit_object_attachments` draws them for every visible object, so an
    // attached object's antennas hang on it.
    if object.header.group_tag.to_be_bytes() != *b"proj" {
        preview
            .antennas
            .extend(crate::objects::antennas::read_antennas(reader, object, markers, frame, name));
    }
    read_gen3_screen_effects(cx, preview);
    // The suck draws from every live screen effect's sum, an attachment's
    // too, with the globals' settings alone (`screen_effect_sample`, ODST
    // tag_test 0x14059A6D0).
    if preview.h3.motion_blur.is_none() && preview.gen3.screen_effects.iter().any(|effect| effect.sucks()) {
        preview.h3.motion_blur = crate::render::render_hud_camera_view_odst::read_h3_motion_blur(reader);
    }
    // VISR too, with the main object's class, which its load kept: the
    // settings belong to the object being looked through.
    if preview.h3.vision.is_none()
        && let Some(class) = preview.h3.vision_class
        && preview.gen3.screen_effects.iter().any(|effect| effect.turns_on_vision())
    {
        preview.h3.vision =
            crate::render::render_hud_camera_view_odst::read_h3_vision_for_class(reader, class).map(Arc::new);
    }
    let lights: Vec<_> = cx.named(lights).collect();
    preview.gen3.flares.extend(cx.named(flares));
    preview.gen3.flares.extend(crate::objects::object_lights_halo3::light_flares(&lights));
    preview.h3.lights.extend(lights);
}

#[cfg(test)]
mod tests {
    use crate::objects::object_attachments::MemoByPath;

    /// A tag attached at several markers reads once, and another path reads
    /// on its own (WP17a-22).
    #[test]
    fn a_path_asked_for_again_is_not_read_again() {
        let mut memo = MemoByPath::default();
        let mut reads = Vec::new();
        for path in ["objects\\light\\a", "objects\\light\\a", "objects\\light\\b"] {
            let read = memo.get_or_read(path, |path| {
                reads.push(path.to_owned());
                Some(path.len())
            });
            assert_eq!(read, Some(path.len()));
        }
        assert_eq!(reads, ["objects\\light\\a", "objects\\light\\b"]);
    }
}
