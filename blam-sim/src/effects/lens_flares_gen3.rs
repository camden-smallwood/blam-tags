//! Where Halo 3, ODST and Reach hang a previewed object's lens flares: at a
//! marker, on a light or on an effect's part, and what each gives the flare
//! it draws. The tag itself and its evaluation are
//! [`lens_flares_halo4`](crate::effects::lens_flares_halo4)'s, by each game's
//! [`FlareRules`](crate::effects::lens_flares::FlareRules).

use crate::objects::object_attachments::ObjectAttachment;
use crate::objects::object_attachments::object_attachments;
use std::sync::Arc;

use blam_tags::TagFile;

use crate::render::render_lens_flares_halo4::H4FlareInput;
use crate::render::render_view::PartFollow;
use crate::effects::effects::EffectTimes;
use crate::effects::effects::for_each_attached_part;
use crate::effects::effects::part_frame;
use crate::effects::effects::part_markers;
use crate::effects::effects::read_part_placement;
use crate::effects::lens_flares_halo4::{H4LensFlare, read_h4_lens_flare};
use crate::objects::object_functions::{FunctionValues, object_value};
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::periodic_functions::transition_function_evaluate;

use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_attachments::attached;
use blam_tags::math::real_math::unit_unless_under_micro;

/// A flare at a marker of the object it is attached to.
#[derive(Debug, Clone)]
pub struct Gen3FlareAt {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub only_under: Option<(String, String)>,
    pub scale_by: String,
    /// The attachment's `secondary scale`, which multiplies the primary.
    pub secondary_by: String,
    /// The attachment's `change color`, which tints it.
    pub change_color: Option<usize>,
    /// Set for a flare an attached effect draws.
    pub by_effect: Option<Gen3EffectScale>,
    /// When its effect's event runs, for a flare an attached effect draws.
    pub event: Option<(Arc<EffectTimes>, usize)>,
    pub flare: Arc<H4LensFlare>,
    /// A light's own flare: the light, whose state colors and scales it.
    pub light: Option<Arc<dyn FlareLight>>,
    /// How it follows its node: `use parent position but world orientation`
    /// keeps its forward still, as its light's is ([`PartFollow`]).
    pub follow: PartFollow,
}

/// What an attached effect's part gives a flare it draws.
pub struct FlarePart {
    pub scale: Gen3EffectScale,
    pub times: Arc<EffectTimes>,
    pub event: usize,
}

/// A light with a flare of its own (`light_submit_lens_flares`), which its
/// state colors and scales and puts out with it.
pub trait FlareLight: std::fmt::Debug + Send + Sync {
    /// `light_update`'s `state.color` and `state.current_scale` this frame,
    /// or none while the light is out.
    fn state(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        time: f32,
        onset: f32,
    ) -> Option<([f32; 3], f32)>;

    /// Seconds since the light was made, which its flare ages by.
    fn age(&self, time: f32, onset: f32) -> f32;

    /// Whether the light changes with time alone (comes on, goes out or
    /// pulses), so its flare keeps the preview drawing as it does.
    fn moves(&self) -> bool {
        false
    }
}

/// Where a light with a flare hangs: its object, node and place on it, the
/// region and permutation it shows under, and its function.
pub struct FlareLightAt {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub only_under: Option<(String, String)>,
    pub scale_by: String,
    /// The light's `use parent position but world orientation`.
    pub world_oriented: bool,
}

/// `effect_generate_lens_flares`' use of the attachment's scale.
#[derive(Debug, Clone, Copy)]
pub struct Gen3EffectScale {
    /// The part's `A scales values` takes in its type's scale, as otherwise the
    /// flare burns at full while the effect runs.
    pub scaled: bool,
}

/// `path`'s flare by its game's rules; none for one that draws only in first
/// person or has nothing to draw.
pub fn read_h3_flare(
    reader: &TagLoader,
    path: &str,
) -> Option<H4LensFlare> {
    read_h4_lens_flare(reader, path).filter(|flare| !flare.flags.first_person_only)
}

/// An object's attached `lens_flare`s, at every marker of each name.
pub fn read_h3_flares(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<Gen3FlareAt> {
    let mut flares = Vec::new();
    // An object with no attachments block reads no attached effects either.
    if crate::tag_files::tag_fields::object_block(object, "attachments").is_none() {
        return flares;
    }
    let flare_group = u32::from_be_bytes(*b"lens");
    // Each game's `render_object` scales an attachment by both its functions
    // and tints it by its change color (H3 Sapien 0x14085F990, ODST
    // 0x1408D4820, Reach 0x140BDC940); an effect's part has only the first.
    let mut place_flare =
        |path: &str,
         found: Vec<RenderModelPreviewMarker>,
         scale_by: String,
         (secondary_by, change_color): (String, Option<usize>),
         part: Option<FlarePart>,
         placed: &dyn Fn(MarkerFrame, usize) -> (MarkerFrame, usize, PartFollow)| {
            let Some(flare) = read_h3_flare(reader, path).map(Arc::new) else {
                return;
            };
            for marker in &found {
                let (place, node) = frame(marker);
                let (place, node, follow) = placed(place, node);
                flares.push(Gen3FlareAt {
                    object: owner,
                    node,
                    position: place.position,
                    forward: place.axes[0],
                    only_under: marker.only_under.clone(),
                    scale_by: scale_by.clone(),
                    secondary_by: secondary_by.clone(),
                    change_color,
                    by_effect: part.as_ref().map(|part| part.scale),
                    event: part.as_ref().map(|part| (Arc::clone(&part.times), part.event)),
                    follow,
                    flare: Arc::clone(&flare),
                    light: None,
                });
            }
        };
    // `object_attachments` names an empty marker `root`.
    for ObjectAttachment {
        path,
        marker: name,
        scale_by,
        secondary_by,
        change_color,
        ..
    } in object_attachments(object, &[flare_group])
    {
        place_flare(
            &path,
            flare_attachment_markers(markers, &name),
            scale_by,
            (secondary_by, change_color),
            None,
            &|place, node| (place, node, PartFollow::Turned),
        );
    }
    for_each_attached_part(reader, object, |part| {
        if part.group == flare_group {
            let effect_part = Some(FlarePart {
                scale: Gen3EffectScale {
                    scaled: part.scaled,
                },
                times: Arc::clone(&part.times),
                event: part.event,
            });
            // The part's own offset and turn, as every other part reader
            // places it (`effect_get_part_to_node`).
            let (offset, yaw, pitch) = read_part_placement(part.part);
            let placed = |place, node| {
                let (place, node, follow) = part.placed(place, node);
                (part_frame(&place, offset, yaw, pitch), node, follow)
            };
            let scale_by = part.effect.scale_by.clone();
            let found = part.effect.locations(markers, &part.marker, &frame);
            place_flare(
                &part.path,
                found,
                scale_by,
                (String::new(), None),
                effect_part,
                &placed,
            );
        }
    });
    flares
}

/// Where a lens flare attachment on `name` hangs (H3 Sapien 0x14085F990,
/// ODST 0x1408D4820, Reach 0x140BDC940, Halo 4 0x140C9B000, H2AMP
/// 0x140C9E280): `root` (an empty name, as `object_attachments` reads it) is
/// one placement at node 0's origin and axes, never a marker named `root`;
/// any other name is each of its markers, at most 16, and none when no
/// marker has it.
pub fn flare_attachment_markers(
    markers: &[RenderModelPreviewMarker],
    name: &str,
) -> Vec<RenderModelPreviewMarker> {
    if name.eq_ignore_ascii_case("root") {
        return vec![RenderModelPreviewMarker {
            name: name.to_owned(),
            node_index: 0,
            position: [0.0; 3],
            axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            scale: 1.0,
            only_under: None,
        }];
    }
    part_markers(markers, name, false)
}

/// `light_submit_lens_flares`: a light's `Lens Flare`, drawn where the
/// light is, by the light's color and scale.
pub fn light_flare(
    at: FlareLightAt,
    flare: Arc<H4LensFlare>,
    light: Arc<dyn FlareLight>,
) -> Gen3FlareAt {
    Gen3FlareAt {
        object: at.object,
        node: at.node,
        position: at.position,
        forward: at.forward,
        only_under: at.only_under,
        scale_by: at.scale_by,
        secondary_by: String::new(),
        change_color: None,
        by_effect: None,
        event: None,
        flare,
        light: Some(light),
        follow: PartFollow::of(at.world_oriented),
    }
}

impl Gen3EffectScale {
    /// `attachments_update` runs the effect only while the function is on.
    pub fn of(self, value: f32) -> f32 {
        match (value > 0.0, self.scaled) {
            (false, _) => 0.0,
            (true, true) => value,
            (true, false) => 1.0,
        }
    }
}

impl Gen3FlareAt {
    /// Where it is and which way it faces, posed: a world-oriented flare
    /// keeps its forward as its light does.
    pub fn posed(&self, bones: Option<&[[f32; 4]]>) -> ([f32; 3], [f32; 3]) {
        self.follow.pose(self.node, self.position, self.forward, bones)
    }

    /// Whether it hangs on its object as an attachment of its own
    /// (`attachment_type == 2`), not as a light's or an effect's flare: only
    /// such a flare's colour curves read the object's functions.
    pub fn object_attached(&self) -> bool {
        self.light.is_none() && self.event.is_none()
    }

    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    /// Every attachment value its scale reads: the primary, and the
    /// secondary, which multiplies it and reads 0 when the frame lacks it.
    pub fn scale_names(&self) -> [&str; 2] {
        [&self.scale_by, &self.secondary_by]
    }

    /// Every object function it reads: its scales', and its color curves'
    /// where it hangs on the object itself.
    pub fn inputs(&self) -> impl Iterator<Item = &str> {
        self.scale_names().into_iter().chain(self.flare.color_inputs().filter(move |_| self.object_attached()))
    }

    pub fn animates(&self) -> bool {
        let moving_light = self.light.as_ref().is_some_and(|light| light.moves());
        self.flare.animates(self.object_attached(), self.light.is_some())
            || self.event.as_ref().is_some_and(|(times, _)| times.moves())
            || moving_light
    }

    /// What it draws and tests from this frame. Its effect's clock runs from
    /// `onset`, when [`Self::scale_name`] came on. The scale is 0 while its
    /// light or its event is out.
    ///
    /// `effect_generate_lens_flares` (ODST Sapien 0x14055E180, Reach
    /// 0x1405BFA30) ages an effect's flare over its event and takes
    /// `1 − falloff(age)` of its scale; `light_submit_lens_flares` (H3 Sapien
    /// 0x140967F90, ODST 0x140A04C50, Reach 0x1410A2B60) ages a light's by
    /// the seconds since the light was made.
    pub fn input(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        time: f32,
        onset: f32,
    ) -> H4FlareInput {
        let (position, forward) = self.posed(bones);
        let (mut tint, mut scale, mut age) = ([1.0; 3], 0.0, 0.0);
        if let Some(light) = &self.light {
            if let Some(state) = light.state(values, change_colors, time, onset) {
                (tint, scale) = state;
                age = light.age(time, onset);
            }
        } else {
            let primary = object_value(values, &self.scale_by);
            scale = self.by_effect.map_or(primary, |effect| effect.of(primary)) * object_value(values, &self.secondary_by);
            if let Some(color) = self.change_color.and_then(|channel| change_colors.get(channel)) {
                tint = *color;
            }
            if let Some((times, event)) = &self.event {
                match times.age(*event, time - onset) {
                    Some(at) => {
                        age = at;
                        scale *= 1.0 - transition_function_evaluate(self.flare.falloff_function, at);
                    }
                    None => scale = 0.0,
                }
            }
        }
        H4FlareInput {
            position,
            // The skinning rows carry the node's scale.
            forward: unit_unless_under_micro(forward),
            scale,
            tint,
            time,
            age,
            object_attached: self.object_attached(),
            effect_autofades: self.event.is_some().then_some(self.flare.flags.autofades),
        }
    }
}

attached!(Gen3FlareAt);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_lens_flares_halo4::bare_flare;

    fn hung(flare: H4LensFlare) -> Gen3FlareAt {
        Gen3FlareAt {
            object: 0,
            node: 0,
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            only_under: None,
            scale_by: "power".to_owned(),
            secondary_by: String::new(),
            change_color: None,
            by_effect: None,
            event: None,
            flare: Arc::new(flare),
            light: None,
            follow: PartFollow::Turned,
        }
    }

    /// An attachment's flare takes both its functions and its change color;
    /// a function the object does not answer puts it out.
    #[test]
    fn an_attached_flare_takes_both_scales_and_its_change_color() {
        let colors = [[1.0; 3], [2.0, 1.0, 0.0], [1.0; 3], [1.0; 3]];
        let values: FunctionValues = [("power".to_owned(), 0.5), ("dim".to_owned(), 0.5)].into_iter().collect();
        let mut at = hung(bare_flare());
        at.secondary_by = "dim".to_owned();
        at.change_color = Some(1);
        let input = at.input(Some(&values), &colors, None, 3.0, 1.0);
        assert_eq!((input.scale, input.tint, input.time, input.age), (0.25, colors[1], 3.0, 0.0));
        assert!(input.object_attached && input.effect_autofades.is_none());
        at.secondary_by = "lost".to_owned();
        assert_eq!(at.input(Some(&values), &colors, None, 3.0, 1.0).scale, 0.0);
    }

    /// The object is asked for the functions its flare's color curves name,
    /// but not for those of a light's or an effect's.
    #[test]
    fn only_an_attached_flares_color_curves_read_the_object() {
        let function = Arc::new(blam_tags::TagFunction::from(blam_tags::BlobFunction::new_constant(1.0)));
        let color = crate::effects::lens_flares::FlareColorCurve { function, input: "heat".to_owned() };
        let mut at = hung(H4LensFlare { time_color: Some(color), ..bare_flare() });
        assert_eq!(at.inputs().collect::<Vec<_>>(), ["power", "", "heat"]);
        at.by_effect = Some(Gen3EffectScale { scaled: false });
        at.event = Some((Arc::new(EffectTimes { events: Vec::new(), loop_start: 0, parallel: false, once: false, offset: 0.0, rolls: None }), 0));
        assert_eq!(at.inputs().collect::<Vec<_>>(), ["power", ""]);
    }

    /// An effect's flare ages over its event from the effect's onset, dims by
    /// its falloff and is out between its events.
    #[test]
    fn an_effects_flare_ages_over_its_event() {
        let times = EffectTimes {
            events: vec![crate::effects::effects::EventTime::of([1.0; 2], [2.0; 2])],
            loop_start: 0,
            parallel: false,
            once: false,
            offset: 0.0,
            rolls: None,
        };
        let mut at = hung(bare_flare());
        at.by_effect = Some(Gen3EffectScale { scaled: false });
        at.event = Some((Arc::new(times), 0));
        let values: FunctionValues = [("power".to_owned(), 0.25)].into_iter().collect();
        let at_time = |time: f32| at.input(Some(&values), &[[1.0; 3]; 4], None, time, 10.0);
        assert_eq!(at_time(10.5).scale, 0.0, "its delay");
        let half = at_time(12.0);
        assert_eq!((half.age, half.scale), (0.5, 0.5), "a linear falloff at half its event");
        assert_eq!(half.effect_autofades, Some(true));
        assert!(!half.object_attached);
    }
}

