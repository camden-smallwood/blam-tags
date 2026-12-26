//! Reach's lights that are drawn while the frame is: those of the structure's
//! lighting info, those that hang on objects and those that effects make.
//!
//! - `screen`: [`ReachLights`], the feature: which lights a view takes, and what
//!   each kind becomes.
//! - `attached`: lights of objects and effects, the cheap ones among them, and
//!   the shadow maps of lamps.
//! - `programs`: the kit's shaders of a light over the picture, and its numbers.

use blam_sim::render::rasterizer_performance_throttles::{LevelThrottles, ThrottleSet};
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

use crate::main::preview_load::{LoadCx, SceneBase};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::MeshId;
use crate::render::render_scene_sink::SceneSink;

mod attached;
mod programs;
mod screen;

pub(crate) use attached::{carrier_shown, carrier_shown_by};
pub(in crate::render) use attached::{depth_copy, lamps_cast, lamps_draw_again, push_shadowed_lights, warm_shadowed_lights};
pub(in crate::render) use programs::{DEPTH_COPY, INSIDE, mark_state};
pub use screen::{ReachLights, moving_light_spheres};

/// Instances of one mesh that a view gives out anew in every frame, to its
/// lights. Where one stands comes from the draw, so the table of instances never
/// changes for them, and two views may give the same one to different lights.
#[derive(Debug, Clone, Copy)]
struct VolumePool {
    first: u32,
    count: u32,
}

impl VolumePool {
    pub fn new(sink: &mut SceneSink, mesh: MeshId, tags: DrawableTags, layer: Layer, count: u32) -> Self {
        let mut first = None;
        for _ in 0..count {
            let slot = sink.instance(Instance {
                mesh,
                transform: IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags,
                pick: PickId::NONE,
                object: None,
                parts: PartChoice::All,
                layer,
            });
            // A sink numbers its instances one after the other.
            first.get_or_insert(slot);
        }
        Self { first: first.unwrap_or_default(), count }
    }

    /// The instance of the `nth` thing of a view; `None`: there are more than
    /// were counted at load.
    pub fn slot(self, nth: usize) -> Option<u32> {
        (nth < self.count as usize).then(|| self.first + nth as u32)
    }

    pub fn rebase(&mut self, at: SceneBase) {
        self.first += at.instance;
    }
}

/// The level's numbers; an object of its own takes those of `globals\defaults\
/// default.performance_throttles`.
pub(in crate::render) fn world_throttles(cx: &LoadCx<'_>) -> LevelThrottles {
    cx.level.map_or_else(
        || LevelThrottles {
            set: ThrottleSet::default(),
            shadow_casters: 5,
            shadow_quality: 1.0,
            screen_lights: 32,
            rerender_lights: 2,
            inline_lights: 6,
            forward_lights: 0,
        },
        |level| LevelThrottles::clone(&level.throttles),
    )
}
