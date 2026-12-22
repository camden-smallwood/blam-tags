//! Objects: a model with pose, regions, colours, functions, lighting and
//! attachments. Owned by B-2.
//!
//! Phase 1 draws no object directly: a scene builder places an object's
//! meshes as [`Instance`](crate::render::render_instance::Instance)s tagged `OBJECT` (with the
//! object's [`PickId`]). Objects are culled here all the same, so the
//! object half of a level is ready for Phase 2's posed draw.
//!
//! Halo 3's devices posed by their `device:position` animation: every
//! device (machine, control, terminal) rests at its placement's position, and
//! a `gear` machine (the cyberdyne jump fans) runs round and round on the
//! level's clock while it has power, as Sapien shows it.
//!
//! The rules, read from Ares and MCC `halo3_sapien.exe`:
//!
//! - **Rest.** `device_place` (Ares `devices.cpp:932`) takes the position
//!   from the position group, else 1 when placed `initially open`, else 0
//!   ([`blam_sim::devices::devices::device_rest`]), sets up the position channel by the
//!   name `position` (`device_setup_position_animation_channel`,
//!   `devices.cpp:1572`: the graph's `device:position`), and forces the first
//!   update, which sets the channel to the position as a playback ratio,
//!   `1 − position` when the placement says `position reversed`
//!   (`device_update`, `devices.cpp:326`; [`device_rest_ratio`]).
//! - **Velocity.** The device postprocess (`0x1409E0EF0`) turns each of
//!   `position transition time` and `depowered position transition time`
//!   (seconds) into a rate: `1 / max(t, 1/30)` when `t` is not 0, else 0
//!   ([`device_position_velocity`](blam_sim::devices::devices::device_position_velocity)).
//! - **Position.** The machine update (`0x1409B4050`, `machine_update` in
//!   Ares `device_machines.cpp:386`), for a machine of type `gear` (2): the
//!   velocity is `power · powered + (1 − power) · depowered`; when its
//!   magnitude is above 0.0001, each tick adds `velocity · tick length` to
//!   the position and takes 1 off it once it reaches 1 ([`gear_position`](blam_sim::devices::devices::gear_position)).
//!   On the level clock from the placement's position at 0 s, that is
//!   `fract(position + velocity · t)`.
//! - **Pose.** The device's position channel is set to the position as a
//!   playback ratio (`set_frame_position_from_playback_ratio`, `0x1406D42A0`
//!   → `0x1405D3430`): frame `clamp(ratio · (frame count − 1), 0, frame
//!   count − 1)` ([`device_frame_position`](blam_sim::devices::devices::device_frame_position)), sampled between its two whole
//!   frames (subframe accurate, nlerp as the object preview blends).
//!
//! The clip is the object preview's decode of the machine's position track
//! (`decode_held_animation`: an overlay over the model's default pose), by
//! node name onto the model's nodes. A device whose graph has no such clip
//! keeps its default pose. A device at rest has its pose built into its
//! vertices (the stored-pose path: [`blam_sim::objects::object_placement::LevelObject::pose`]),
//! so its shadow and picking take it too; a turning gear's pose is set per
//! draw, its shadow caster's too (`shadows::PosedShadowGenerate`).
//!
//! Halo 3 and ODST (one compose path), Reach and Halo 4 (their composes call
//! [`halo3_device_poses`] and set [`DeviceAnimations`] on their object
//! materials). Reach's and Halo 4's rules are the same in MCC: device
//! postprocess Reach Sapien `0x141158650`, Halo 4 Sapien `0x1412F2B40`;
//! gear branch of the machine update Reach `0x1411337C0`, Halo 4
//! `0x1412D7100` (`cmp word [def+284h], 2` at `0x1412D730E`, position at
//! `+488h` wrapped at 1).
//!
//! - **Power.** The `device:power` channel rests at its first frame over
//!   the position's pose, whatever the power ([`device_clip`]): an overlay
//!   adds onto it, a base animation replaces it ([`lay_power_rest_frame`]).
//!   Halo 3 and ODST (their kits' `bfg`, `bfg_turret`, `bfg_turret_lake`,
//!   `island_test`) and Halo 4 (control panels, cannons, rings: mostly base
//!   animations) ([`lays_power`]).
//! - **Function values.** A device exports `position` and `power` as they
//!   stand (`device_compute_function_value`, MCC `0x1409D7C50`; Halo 4
//!   `0x1412BBD00`), so a turning gear's `position` runs with it
//!   ([`device_function_values`](blam_sim::devices::devices::device_function_values)); the gear branch zeroes the position
//!   velocity, so `change_in_position` stays 0.
//!
//! Not done: the tick (a gear's pose follows the clock between ticks).
//!
//! Ares `render/render_objects`: objects in the scene.
//!
//! A scene object's attached sphere and where its descendants are located
//! from (moved from Baboon's `next::level::object_location`; the contact
//! cluster, `object_find_initial_location`, is blam-sim's
//! `objects::objects::sphere_contact_cluster`).

use blam_tags::math::real_math::BoundingSphere;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::PickId;

/// A model in the mesh cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ModelId(pub u32);

/// An animation pose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoseId(pub u32);

/// An object's index in [`Scene::objects`](crate::render::render_scene::Scene::objects).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjectId(pub u32);

/// Which permutation each region draws (`None`: the region draws nothing),
/// by the render model's region index.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegionMask {
    pub permutations: Vec<Option<u16>>,
    /// The render model's instance placements the object's variant chose
    /// (`LevelObjects::chosen_instances`), bit `i` placement `i`; which of
    /// them draw is the permutations' masks' say.
    pub instances: u128,
}

/// Where an object's function values sit in the scene's function table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FunctionSlot(pub u32);

/// How an object is lit.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub enum ObjectLighting {
    #[default]
    None,
    /// A sampled light probe, by index in the scene's probe table.
    Probe(u32),
}

/// One placed object.
#[derive(Debug, Clone)]
pub struct ObjectInstance {
    pub model: ModelId,
    pub transform: [f32; 12],
    pub pose: Option<PoseId>,
    pub regions: RegionMask,
    pub change_colors: [[f32; 3]; 4],
    pub functions: FunctionSlot,
    pub lighting: ObjectLighting,
    pub attachments: Vec<ObjectId>,
    pub pick: PickId,
    /// The object's bounding sphere, world space.
    pub sphere: BoundingSphere,
    /// Its model's fade. In Halo 3 and ODST an attachment has its ultimate
    /// parent's (2-h3-placed §11, `object_fades_from_itself`).
    pub fade: FadeRange,
}

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::animations::animation_pose::{DecodedAnimationPose, PreviewNodeTransform};
use blam_sim::objects::object_placement::ObjectType;
use blam_sim::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;



use blam_sim::devices::devices::{DEVICE_POSITION_ANIMATION, DEVICE_POWER_ANIMATION, DeviceAnimation, GEAR_VELOCITY_EPSILON, gear_rates, gear_velocity, gear_wrap, device_rest_ratio, is_replacement, lay_base_frame};

/// A level's turning devices by object index ([`halo3_device_poses`]), as
/// its object materials look them up per draw.
pub type DeviceAnimations = Arc<[Option<Arc<DeviceAnimation>>]>;

/// The pose rows a draw of the object `pick` names takes at scene time
/// `time`: its turning device's ([`DeviceAnimation::rows_at`]), else none
/// (the default pose, or the pose built into its vertices).
pub fn device_pose_for(animations: Option<&[Option<Arc<DeviceAnimation>>]>, pick: Option<crate::render::render_instance::PickId>, time: f32) -> Vec<[f32; 4]> {
    use crate::render::render_picking::Picked;
    let Some(Picked::Object(index)) = pick.map(|p| p.decode()) else { return Vec::new() };
    match animations.and_then(|a| a.get(index as usize)).and_then(Option::as_ref) {
        Some(animation) => animation.rows_at(time).to_vec(),
        None => Vec::new(),
    }
}

/// The node that carries each part's sort point, by scene mesh: the object
/// meshes left at their default pose that have a transparent part to sort,
/// which a turning device or a looping scenery poses at each draw.
#[derive(Debug, Clone, Default)]
pub struct MeshSortNodes(HashMap<u32, Arc<[usize]>>);

impl MeshSortNodes {
    /// `mesh`'s `parts` follow `nodes`, one a part.
    pub(crate) fn record(&mut self, mesh: MeshId, parts: &[MeshPart], nodes: Vec<usize>) {
        if parts.iter().any(|part| part.kind == PartKind::Transparent && part.sort.is_some()) {
            self.0.insert(mesh.0, nodes.into());
        }
    }

    /// How an instance of `mesh` moves its parts' sort points while
    /// `rows_at` (the skinning rows at a scene time) poses it; none where
    /// nothing of it sorts.
    pub(crate) fn motion(&self, mesh: MeshId, rows_at: impl Fn(f32) -> Arc<Vec<[f32; 4]>> + Send + Sync + 'static) -> Option<Arc<dyn InstanceMotion>> {
        let nodes = self.0.get(&mesh.0)?;
        Some(Arc::new(ClockSortPose::new(Arc::clone(nodes), rows_at)))
    }
}

/// Have the transparent parts of the turning devices (`animations`, by
/// object) among `instances` of `scene` sort where their nodes are at each
/// draw, as the games place a part's sort point by its skinning matrix (H3
/// Sapien `0x14085B620`, Reach Sapien `0x140BAE790`, Halo 4 Sapien
/// `0x140C7B7B0`). A device at rest has its pose in its mesh already.
pub(crate) fn sort_turning_devices(scene: &mut Scene, instances: std::ops::Range<u32>, animations: &[Option<Arc<DeviceAnimation>>], nodes: &MeshSortNodes) {
    use crate::render::render_picking::Picked;
    for index in instances {
        let Some(instance) = scene.instances.get(index as usize) else { continue };
        let Picked::Object(object) = instance.pick.decode() else { continue };
        let Some(animation) = animations.get(object as usize).cloned().flatten() else { continue };
        let Some(motion) = nodes.motion(instance.mesh, move |time| animation.rows_at(time)) else { continue };
        scene.moving.insert(index, motion);
    }
}

/// A single-node gear whose rest pose is built into its vertices (Halo 2's
/// level objects, `halo2_compose`), turned by moving its instance
/// (`Scene::moving`): `placement ∘ S(t) ∘ S(rest)⁻¹`, `S` the node's
/// skinning matrix. Exact only while every vertex rides the one node.
pub struct BakedGearMotion {
    placement: [f32; 12],
    rest_inverse: [f32; 12],
    animation: DeviceAnimation,
}

/// Node 0's skinning rows (`world × inverse bind`, three) as a column-major
/// affine matrix; the identity without them.
fn node0_columns(rows: &[[f32; 4]]) -> [f32; 12] {
    match rows {
        [r0, r1, r2, ..] => [r0[0], r1[0], r2[0], r0[1], r1[1], r2[1], r0[2], r1[2], r2[2], r0[3], r1[3], r2[3]],
        _ => blam_tags::math::matrix_math::IDENTITY_TRANSFORM,
    }
}

impl BakedGearMotion {
    /// `animation` turning the instance placed at `placement`, whose vertices
    /// hold the rest pose `rest_rows` (empty: the default pose).
    pub fn new(placement: [f32; 12], rest_rows: &[[f32; 4]], animation: DeviceAnimation) -> Self {
        Self { placement, rest_inverse: blam_tags::math::matrix_math::affine_inverse(&node0_columns(rest_rows)), animation }
    }
}

impl InstanceMotion for BakedGearMotion {
    fn transform_at(&self, time: f32) -> Option<[f32; 12]> {
        use blam_tags::math::matrix_math::compose;
        let turned = node0_columns(&self.animation.rows_at(time));
        Some(compose(&self.placement, &compose(&turned, &self.rest_inverse)))
    }
}

/// A decoded position channel: its skeleton's node names and frames.
pub type PositionClip = Arc<(Vec<String>, Vec<Vec<PreviewNodeTransform>>)>;

/// The group tag of a device definition group, for the object preview's
/// entry (`obje` for one not listed).
fn device_group_tag(group: Option<u32>) -> [u8; 4] {
    match group.map(u32::to_be_bytes) {
        Some(tag) if matches!(&tag, b"mach" | b"ctrl" | b"term" | b"argd") => tag,
        _ => *b"obje",
    }
}

/// The decoded position clip of the device `definition`; `Ok(None)`
/// when its graph has none (the game sets up no channel then).
pub fn position_clip(host: &crate::host::Host, source: &blam_tags::tag_file_backends::TagSource, definition: &TagReference) -> Result<Option<PositionClip>, String> {
    device_clip(host, source, definition, false)
}

/// [`position_clip`], and when `power` the device's [`DEVICE_POWER_ANIMATION`]
/// laid over each of its frames at the power clip's first frame: the power
/// channel (set up by `device_place` at playback ratio 0, the channel
/// settings' default) is applied after the position channel
/// (`device_preprocess_node_orientations`), and `device_update` moves it only
/// while the power moves toward its group's value, which at rest it never
/// does (MCC `halo3_sapien.exe`: `device_place` `0x1409D8A80` sets the power
/// to its group's value; `device_update` `0x1409D9B20` touches the power
/// channel only when that value differs or the power velocity is not 0;
/// `device_preprocess_node_orientations` `0x1409D8C80`; settings constructor
/// `0x1404BAC30` ratio 0). How it lays: [`lay_power_rest_frame`]. A device
/// with a power clip and no position clip: its default pose with the power
/// laid over it, one frame.
pub fn device_clip(host: &crate::host::Host, source: &blam_tags::tag_file_backends::TagSource, definition: &TagReference, power: bool) -> Result<Option<PositionClip>, String> {
    use blam_sim::devices::devices::decode_halo4_device_animation;
    use blam_sim::tag_files::object_load::{object_model_tag, read_entry_tag};
    use blam_tags::game::GameId;

    let entry = loose_definition_entry(source, definition, device_group_tag(definition.group))?;
    let decoded = if matches!(source.game(), Some(GameId::Halo4 | GameId::Halo2Amp)) {
        let model = read_entry_tag(&**host, source, &entry).and_then(|tag| object_model_tag(&**host, source, tag));
        let Ok(model) = model else { return Ok(None) };
        decode_halo4_device_animation(
            &model,
            |path, extension, group| host.read_shared_tag(source, path, extension, group),
            power,
        )?
    } else {
        decode_device_clip_with_host(host, source, &entry, power)?
    };
    let Some(decoded) = decoded else { return Ok(None) };
    if decoded.frames.is_empty() {
        return Err("the device animation has no frames".to_owned());
    }
    Ok(Some(Arc::new((decoded.skeleton_names, decoded.frames))))
}

fn decode_device_clip_with_host(
    host: &crate::host::Host,
    source: &blam_tags::tag_file_backends::TagSource,
    entry: &blam_tags::tag_file_backends::TagEntry,
    power: bool,
) -> Result<Option<DecodedAnimationPose>, String> {
    let Ok(clips) = host.list_model_animations(source, entry) else { return Ok(None) };
    let find = |name: &str| clips.iter().position(|clip| clip.playable && clip.name == name);
    let position = find(DEVICE_POSITION_ANIMATION).map(|index| host.decode_held_animation(source, entry, index, &[])).transpose()?;
    let power_clip = if power { find(DEVICE_POWER_ANIMATION).map(|index| (index, clips[index].kind)) } else { None };
    let decoded = match (position, power_clip) {
        (Some(mut decoded), _) => {
            if let Some((power, kind)) = power_clip {
                lay_power_rest_frame(host, source, entry, power, kind, &decoded.skeleton_names, &mut decoded.frames)?;
            }
            decoded
        }
        (None, Some((power, "JMO"))) => host.decode_overlays_at_rest(source, entry, &[(power, 0.0)])?,
        (None, Some((power, kind))) => {
            let mut decoded = host.decode_held_animation(source, entry, power, &[])?;
            if is_replacement(kind) {
                return Err(format!("`{DEVICE_POWER_ANIMATION}` is a replacement ({kind}), not laid"));
            }
            decoded.frames.truncate(1);
            decoded
        }
        (None, None) => return Ok(None),
    };
    Ok(Some(decoded))
}

/// The power clip `power` (of JMA-family `kind`) at its first frame laid
/// over each of `frames` (rows named by `skeleton_names`), as the power
/// channel applies at full weight over the position channel's pose: an
/// overlay adds onto it (`lay_overlay_frame`, Halo 3's runtime overlay); a
/// base animation replaces every node it holds (the solver's blend method
/// for a non-overlay at full weight is no blend, a copy: Ares
/// `animation_compute_orientations.cpp:297`; MCC Halo 4 Sapien `0x14069EC40`
/// picks method 0 for an animation of type other than overlay (2) at weight
/// above 0.9999, by the channel apply `0x14063ED90` → `0x1406103D0`, at
/// weight 1 from `device_preprocess_node_orientations` `0x1412BD250`)
/// ([`lay_base_frame`]). A replacement is not laid (`Err`).
fn lay_power_rest_frame(
    host: &crate::host::Host,
    source: &blam_tags::tag_file_backends::TagSource,
    entry: &blam_tags::tag_file_backends::TagEntry,
    power: usize,
    kind: &str,
    skeleton_names: &[String],
    frames: &mut [Vec<PreviewNodeTransform>],
) -> Result<(), String> {
    if kind == "JMO" {
        return host.lay_overlay_frame(source, entry, power, 0, skeleton_names, frames);
    }
    if is_replacement(kind) {
        return Err(format!("`{DEVICE_POWER_ANIMATION}` is a replacement ({kind}), not laid"));
    }
    let base = host.decode_held_animation(source, entry, power, &[])?;
    let first = base.frames.first().ok_or_else(|| format!("`{DEVICE_POWER_ANIMATION}` has no frames"))?;
    lay_base_frame(skeleton_names, frames, &base.skeleton_names, first);
    Ok(())
}

/// Whether `source`'s devices lay their power channel's rest frame
/// ([`device_clip`]): Halo 3 and ODST, read in their MCC Sapien, and Halo 4
/// (`device_preprocess_node_orientations` `0x1412BD250`: the position
/// channel, then the power channel, each at weight 1; its `device:power`
/// clips are mostly base animations). Reach's and Halo 2's kits carry none
/// and their order is not read.
fn lays_power(source: &blam_tags::tag_file_backends::TagSource) -> bool {
    use blam_tags::game::GameId;
    matches!(source.game(), Some(GameId::Halo3 | GameId::Halo3Odst | GameId::Halo4))
}

/// Pose `objects`' devices (module doc): each device at rest gets its pose
/// at its rest ratio built in ([`blam_sim::objects::object_placement::LevelObject::pose`]);
/// each powered gear machine whose velocity moves it is returned, by object
/// index, to pose per draw. Each definition is read and decoded once; what
/// cannot be decoded is noted and keeps the default pose.
pub fn halo3_device_poses(host: &crate::host::Host, source: &blam_tags::tag_file_backends::TagSource, p: &BackendTags, objects: &mut Halo3LevelObjects, notes: &mut Vec<String>) -> Vec<Option<Arc<DeviceAnimation>>> {
    let mut rates: HashMap<TagReference, Option<(f32, f32, bool)>> = HashMap::new();
    let mut clips: HashMap<TagReference, Option<PositionClip>> = HashMap::new();
    let mut out = vec![None; objects.objects.len()];
    let power = lays_power(source);
    for index in 0..objects.objects.len() {
        let object = &objects.objects[index];
        let Some(device) = object.device else { continue };
        if object.pose.is_some() {
            continue;
        }
        let Some(model) = object.model.and_then(|m| objects.models.get(m as usize)) else { continue };
        let Some(definition) = objects.definition_of(index) else { continue };
        let tag = definition.tag.clone();
        // A power clip that cannot be laid leaves the position's pose.
        let clip = clips.entry(tag.clone()).or_insert_with(|| match device_clip(host, source, &tag, power) {
            Ok(clip) => clip,
            Err(why) => {
                notes.push(format!("device pose: {}: {why}", tag.path));
                if power { position_clip(host, source, &tag).ok().flatten() } else { None }
            }
        });
        let Some(clip) = clip.clone() else { continue };
        // A gear turns with the clock from its position (the machine update
        // reads the position as it is, never reversed).
        let gear = if object.kind == ObjectType::Machine { *rates.entry(tag.clone()).or_insert_with(|| gear_rates(p, &tag)) } else { None };
        let velocity = gear.map_or(0.0, |(powered, depowered, _)| gear_velocity(device.power, powered, depowered));
        if velocity.abs() > GEAR_VELOCITY_EPSILON {
            let wrap = gear_wrap(gear.is_some_and(|(_, _, drops)| drops), clip.1.len());
            out[index] = Some(Arc::new(DeviceAnimation::new(&model.nodes, &clip.0, &clip.1, device.position, velocity).with_wrap(wrap)));
            continue;
        }
        let rest = DeviceAnimation::new(&model.nodes, &clip.0, &clip.1, device_rest_ratio(&device), 0.0);
        let rows = rest.rows_at(0.0);
        objects.objects[index].pose = Some(Arc::from(rows.as_slice()));
    }
    objects.find_live(&out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::devices::devices::DeviceFunctions;
    use blam_sim::models::render_model_markers::RenderModelPreviewNode;
    use blam_sim::objects::object_functions::live::LiveObject;

    /// With `BLAM_TEST_H3EK`: cyberdyne's two jump fans turn (gear machines
    /// at 5/3 a second, their `device:position` decoded), and their rows
    /// differ between two moments a fifth of a turn apart. The control: a
    /// brute target (a machine of another type) gets none.
    #[test]
    fn cyberdyne_jump_fans_turn() {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("levels/multi/cyberdyne/cyberdyne.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let level = level_load(&provider, "levels\\multi\\cyberdyne\\cyberdyne", None, &CreationOptions::default()).expect("cyberdyne loads");
        let mut objects = crate::render::render_objects::halo3_level_objects(&level, &Default::default(), &provider);
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let mut notes = Vec::new();
        let animations = halo3_device_poses(&crate::host::test_host(), &source, &provider, &mut objects, &mut notes);
        let path = |i: usize| objects.definition_of(i).map_or(String::new(), |d| d.tag.path.clone());
        let fans: Vec<usize> = (0..objects.objects.len()).filter(|&i| path(i).ends_with("jump_fan")).collect();
        assert_eq!(fans.len(), 2, "two jump fans; notes {notes:?}");
        for &fan in &fans {
            let animation = animations[fan].as_ref().unwrap_or_else(|| panic!("fan {fan} turns; notes {notes:?}"));
            assert!((animation.velocity() - 1.0 / 0.6).abs() < 1e-4, "{animation:?}");
            assert!((animation.position_at(0.12) - 0.2).abs() < 1e-4);
            assert_ne!(animation.rows_at(0.0), animation.rows_at(0.12), "the blades move");
            assert!(objects.objects[fan].pose.is_none(), "a turning gear's pose is set per draw, not built in");
        }
        let targets: Vec<usize> = (0..objects.objects.len()).filter(|&i| path(i).ends_with("brute_target")).collect();
        assert!(!targets.is_empty() && targets.iter().all(|&t| animations[t].is_none()), "control: not a gear");
    }

    /// With `BLAM_TEST_H3EK`: a door (`waste_door_small`, type door) rests
    /// at its position's frame: placed open its rows differ from placed
    /// closed (the control), and open but reversed rests as closed does.
    #[test]
    fn a_door_rests_open_or_closed_by_its_placement() {
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let path = "objects\\levels\\solo\\070_waste\\waste_door_small\\waste_door_small";
        let file = tags.join(format!("{}.device_machine", path.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"mach")), path: path.to_owned() };
        let mut warnings = Vec::new();
        let (_, model) = blam_sim::objects::object_definitions::halo3_object_definition(&provider, &tag, &mut warnings).expect("the door reads");
        let model = model.expect("the door has a model");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        let clip = position_clip(&crate::host::test_host(), &source, &tag).expect("decodes").expect("the door has a `device:position`");
        let rest = |position: f32, reversed: bool| {
            let ratio = device_rest_ratio(&blam_sim::devices::devices::DeviceRest { position, power: 1.0, reversed });
            DeviceAnimation::new(&model.nodes, &clip.0, &clip.1, ratio, 0.0).rows_at(0.0)
        };
        let (closed, open) = (rest(0.0, false), rest(1.0, false));
        assert_ne!(closed, open, "control: open and closed rest apart");
        assert_eq!(rest(1.0, true), closed, "open but reversed rests as closed");
        assert_eq!(rest(0.0, true), open);
    }

    /// With `game`'s kit: the gear machine `path` reads as a gear at
    /// `1 / seconds` a second, decodes its `device:position`, and its rows
    /// move between two moments; the control: at velocity 0 they hold.
    fn a_kit_gear_turns(game: blam_tags::game::GameId, path: &str, seconds: f32) {
        let tags = blam_tags::test_kits::game_kit_tags(game).unwrap_or_default();
        let file = tags.join(format!("{}.device_machine", path.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing(blam_tags::test_kits::kit_var(game).unwrap_or("kit"), &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(game, &tags, &definitions);
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"mach")), path: path.to_owned() };
        let (powered, _, _) = gear_rates(&provider, &tag).expect("a gear");
        assert!((powered - 1.0 / seconds).abs() < 1e-6, "{powered}");
        let mut warnings = Vec::new();
        let (_, model) = blam_sim::objects::object_definitions::halo3_object_definition(&provider, &tag, &mut warnings).expect("the machine reads");
        let model = model.expect("a model");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, game);
        let clip = position_clip(&crate::host::test_host(), &source, &tag).expect("decodes").expect("a `device:position`");
        let turning = DeviceAnimation::new(&model.nodes, &clip.0, &clip.1, 0.0, powered);
        assert_ne!(turning.rows_at(0.0), turning.rows_at(seconds * 0.25), "it turns");
        let still = DeviceAnimation::new(&model.nodes, &clip.0, &clip.1, 0.0, 0.0);
        assert_eq!(still.rows_at(0.0), still.rows_at(seconds * 0.25), "control: no velocity, no turn");
    }

    /// Reach (same rules, Sapien `0x141158650`, `0x1411337C0`): the small
    /// wind turbine, a gear at 3 s a turn.
    #[test]
    fn a_reach_gear_turns() {
        a_kit_gear_turns(blam_tags::game::GameId::HaloReach, "objects\\props\\human\\pioneer\\farm\\wind_turbine_small\\wind_turbine_small", 3.0);
    }

    /// Halo 4 (Sapien `0x1412F2B40`, `0x1412D7100`): deadlycrossing's
    /// spinning asteroid, a gear at 350 s a turn.
    #[test]
    fn a_halo4_gear_turns() {
        a_kit_gear_turns(blam_tags::game::GameId::Halo4, "levels\\dlc\\ca_deadlycrossing\\objects\\ca_deadlycrossing_asteroidspin_a\\ca_deadlycrossing_asteroidspin_a", 350.0);
    }

    /// A baked single-node gear's instance turns from its placement: at the
    /// rest moment it stands where it was placed (its vertices hold the rest
    /// pose), a quarter of the way on it has turned; the control, at
    /// velocity 0, never moves.
    #[test]
    fn a_baked_gear_moves_its_instance() {
        use blam_tags::math::RealQuaternion;
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let nodes = vec![RenderModelPreviewNode { name: "wheel".to_owned(), parent: -1, bind_rotation: [0.0, 0.0, 0.0, 1.0], bind_translation: [0.0; 3], inverse_bind: identity }];
        let names = vec!["wheel".to_owned()];
        let turn = |k: f32| {
            let half = k * std::f32::consts::FRAC_PI_4;
            PreviewNodeTransform { rotation: RealQuaternion { i: 0.0, j: 0.0, k: half.sin(), w: half.cos() }.to_array(), translation: [0.0; 3], scale: 1.0 }
        };
        let frames: Vec<Vec<PreviewNodeTransform>> = (0..5).map(|f| vec![turn(f as f32)]).collect();
        let placement = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 20.0, 30.0];
        let rest = DeviceAnimation::new(&nodes, &names, &frames, 0.0, 0.0).rows_at(0.0);
        let motion = BakedGearMotion::new(placement, &rest, DeviceAnimation::new(&nodes, &names, &frames, 0.0, 1.0));
        let at_rest = motion.transform_at(0.0).expect("placed");
        assert!(at_rest.iter().zip(&placement).all(|(a, b)| (a - b).abs() < 1e-5), "{at_rest:?}");
        let turned = motion.transform_at(0.25).expect("placed");
        assert!(turned[0].abs() < 1e-5 && (turned[1] - 1.0).abs() < 1e-5, "a quarter turn: {turned:?}");
        assert_eq!(&turned[9..], &placement[9..], "it turns in place");
        let still = BakedGearMotion::new(placement, &rest, DeviceAnimation::new(&nodes, &names, &frames, 0.0, 0.0));
        assert_eq!(still.transform_at(0.25), still.transform_at(0.0), "control: no velocity");
    }

    /// A level object's transparent parts sort where their nodes are: with a
    /// stored pose the point is posed as the mesh's vertices are, and a
    /// turning gear's follows the clock while its instance stays put. The
    /// controls: a still object on the same mesh, and a mesh with nothing
    /// transparent, get no motion.
    #[test]
    fn level_object_sort_points_follow_their_nodes() {
        use crate::render::render_mesh::SortPoint;
        use crate::render_methods::render_method_submit::MaterialId;
        use blam_sim::models::models::BatchSortPosition;
        use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let node = |name: &str, parent: i16| RenderModelPreviewNode { name: name.to_owned(), parent, bind_rotation: [0.0, 0.0, 0.0, 1.0], bind_translation: [0.0; 3], inverse_bind: identity };
        let nodes = [node("cage", -1), node("wheel", 0)];
        // The wheel slides along x, four units in the clip.
        let frames: Vec<Vec<PreviewNodeTransform>> = (0..5).map(|f| vec![PreviewNodeTransform { rotation: [0.0, 0.0, 0.0, 1.0], translation: [f as f32, 0.0, 0.0], scale: 1.0 }]).collect();
        let turning = Arc::new(DeviceAnimation::new(&nodes, &["wheel".to_owned()], &frames, 0.0, 1.0));
        let place = BatchSortPosition { point: [0.0, 2.0, 0.0], node: 1, farther: 0.1 };

        let stored = turning.rows_at(0.5);
        let vertex = RenderModelVertex { position: place.point, node_indices: [1.0, 0.0, 0.0, 0.0], node_weights: [1.0, 0.0, 0.0, 0.0], ..RenderModelVertex::default() };
        let posed = SortPoint::of_batch(place, Some(&stored));
        assert_eq!(posed.position, pose_preview_vertices(&[vertex], &stored)[0].position);
        assert_ne!(posed.position, place.point, "the pose moves it");
        assert_eq!(posed.farther, 0.1);

        let part = |kind: PartKind, sort: Option<SortPoint>| MeshPart { index_start: 0, index_count: 3, material: MaterialId(0), kind, sort };
        let glass = [part(PartKind::Opaque, None), part(PartKind::Transparent, Some(SortPoint::of_batch(place, None)))];
        let mut sort_nodes = MeshSortNodes::default();
        sort_nodes.record(MeshId(0), &glass, vec![0, place.node]);
        sort_nodes.record(MeshId(1), &glass[..1], vec![0]);
        let placed = |mesh: u32, object: u32| Instance {
            mesh: MeshId(mesh),
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags: DrawableTags::OBJECT,
            pick: PickId::object(object),
        };
        let mut scene = Scene { instances: vec![placed(0, 0), placed(0, 1), placed(1, 0)], ..Scene::default() };
        sort_turning_devices(&mut scene, 0..3, &[Some(Arc::clone(&turning)), None], &sort_nodes);
        assert_eq!(scene.moving.keys().copied().collect::<Vec<_>>(), [0]);
        assert_eq!(scene.placed(0), Some(IDENTITY_TRANSFORM), "the instance stays put");
        for time in [0.0, 0.25, 0.5] {
            let at = scene.moving[&0].pose_sort_point(1, place.point, time);
            assert_eq!(at, SortPoint::of_batch(place, Some(&turning.rows_at(time))).position, "at {time}");
        }
        assert_ne!(scene.moving[&0].pose_sort_point(1, place.point, 0.0), scene.moving[&0].pose_sort_point(1, place.point, 0.5));
    }

    /// With `BLAM_TEST_H2EK`: zanzibar's big wheel is a gear at 30 s a turn
    /// whose `device:position` decodes over one node (what `halo2_compose`
    /// turns by its instance); the control: the house gate, a door, is no
    /// gear.
    #[test]
    fn zanzibar_big_wheel_is_a_one_node_gear() {
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo2).unwrap_or_default();
        let wheel = "scenarios\\objects\\multi\\zanzibar\\big_wheel\\big_wheel";
        let file = tags.join(format!("{}.device_machine", wheel.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H2EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo2, &tags, &definitions);
        let tag = |path: &str| TagReference { group: Some(u32::from_be_bytes(*b"mach")), path: path.to_owned() };
        let (powered, depowered, drops) = gear_rates(&provider, &tag(wheel)).expect("a gear");
        assert!((powered - 1.0 / 30.0).abs() < 1e-6 && depowered == 0.0 && !drops, "{powered} {depowered} {drops}");
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo2);
        let clip = position_clip(&crate::host::test_host(), &source, &tag(wheel)).expect("decodes").expect("a `device:position`");
        assert_eq!((clip.0.len(), clip.1.len()), (1, 5), "one node, five frames");
        assert_ne!(clip.1[0][0].rotation, clip.1[2][0].rotation, "the wheel turns over the clip");
        let gate = "scenarios\\objects\\multi\\zanzibar\\house_gate\\house_gate";
        assert!(gear_rates(&provider, &tag(gate)).is_none(), "control: the gate is no gear");
    }

    /// Halo 2 Anniversary (Sapien `0x1412F16C0`, gear branch `0x1412CC40A`):
    /// ca_zanzibar's centre wheel, a gear at 25 s a turn (its flags drop no
    /// frame).
    #[test]
    fn ca_zanzibar_center_wheel_turns() {
        a_kit_gear_turns(blam_tags::game::GameId::Halo2Amp, "levels\\sway\\ca_zanzibar\\objects\\h2a_center_wheel\\h2a_center_wheel", 25.0);
    }

    /// A turning gear's level state reads its function values at the
    /// clock's position; the control, a gear at rest (no animation), keeps
    /// its rest values at every time.
    #[test]
    fn a_turning_gears_values_follow_the_clock() {
        use crate::render_methods::render_method_submit::Halo3LevelObjectState;
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let nodes = vec![RenderModelPreviewNode { name: "wheel".to_owned(), parent: -1, bind_rotation: [0.0, 0.0, 0.0, 1.0], bind_translation: [0.0; 3], inverse_bind: identity }];
        let rest = PreviewNodeTransform { rotation: [0.0, 0.0, 0.0, 1.0], translation: [0.0; 3], scale: 1.0 };
        let frames = vec![vec![rest]; 5];
        let device = DeviceFunctions::new(None, Default::default(), 1.0, 0);
        let animation = Arc::new(DeviceAnimation::new(&nodes, &["wheel".to_owned()], &frames, 0.0, 0.5));
        let turning = Halo3LevelObjectState {
            functions: Some(device.values_at(0.0, 0.0)),
            live: Some(Arc::new(LiveObject::turning_device(device.clone(), Arc::clone(&animation)))),
            animation: Some(animation),
            ..Default::default()
        };
        let at = |state: &Halo3LevelObjectState, time: f32| state.functions_at(time).expect("values")["position"];
        assert_eq!(at(&turning, 0.0), 0.0);
        assert!((at(&turning, 1.0) - 0.5).abs() < 1e-6, "half a turn on at 1 s");
        assert!((at(&turning, 3.0) - 0.5).abs() < 1e-6, "wrapped");
        let still = Halo3LevelObjectState { functions: Some(device.values_at(0.0, 0.0)), ..Default::default() };
        assert_eq!(at(&still, 1.0), 0.0, "control: no animation, the rest value");
    }

    /// With `BLAM_TEST_H3EK`: the bfg's `device:power` (an overlay whose
    /// first frame turns a node) is laid at its first frame over the
    /// position's pose, so its rest rows differ from the position's alone;
    /// the control: the waste door, with no power clip, rests the same
    /// either way. The Halo 3 kit lays power ([`lays_power`]).
    #[test]
    fn a_bfg_rests_at_its_power_clips_first_frame() {
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let bfg = "objects\\levels\\shared\\bfg\\bfg";
        let file = tags.join(format!("{}.device_machine", bfg.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        assert!(lays_power(&source), "Halo 3 lays the power channel");
        let rows = |path: &str, power: bool| {
            let tag = TagReference { group: Some(u32::from_be_bytes(*b"mach")), path: path.to_owned() };
            let mut warnings = Vec::new();
            let (_, model) = blam_sim::objects::object_definitions::halo3_object_definition(&provider, &tag, &mut warnings).expect("reads");
            let model = model.expect("a model");
            let clip = device_clip(&crate::host::test_host(), &source, &tag, power).expect("decodes").expect("a device clip");
            DeviceAnimation::new(&model.nodes, &clip.0, &clip.1, 0.0, 0.0).rows_at(0.0)
        };
        assert_ne!(rows(bfg, true), rows(bfg, false), "the power clip's first frame moves the bfg");
        let door = "objects\\levels\\solo\\070_waste\\waste_door_small\\waste_door_small";
        assert_eq!(rows(door, true), rows(door, false), "control: no power clip, no change");
    }

    /// Reach's and Halo 4's level draws read their object's function values
    /// from the level's table: a turning gear's `position` on the clock; the
    /// controls: without a table (what they read before) and for a draw that
    /// is no object's, none.
    #[test]
    fn level_draws_read_their_objects_functions() {
        use crate::render_methods::render_method_submit::Halo3LevelObjectState;
        use crate::render::render_instance::PickId;
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let nodes = vec![RenderModelPreviewNode { name: "wheel".to_owned(), parent: -1, bind_rotation: [0.0, 0.0, 0.0, 1.0], bind_translation: [0.0; 3], inverse_bind: identity }];
        let device = DeviceFunctions::new(None, Default::default(), 1.0, 1);
        let animation = Arc::new(DeviceAnimation::new(&nodes, &[], &[Vec::new()], 0.0, 0.25));
        let turning = Halo3LevelObjectState {
            functions: Some(device.values_at(0.0, 0.0)),
            live: Some(Arc::new(LiveObject::turning_device(device, Arc::clone(&animation)))),
            animation: Some(animation),
            ..Default::default()
        };
        let table = vec![Halo3LevelObjectState::default(), turning];
        let read = |objects: Option<&[Halo3LevelObjectState]>, pick: PickId| Halo3LevelObjectState::functions_for(objects, Some(pick), 2.0);
        let values = read(Some(&table), PickId::object(1)).expect("the gear's values");
        assert!((values["position"] - 0.5).abs() < 1e-6, "half a turn at 2 s: {values:?}");
        assert_eq!(values["power"], 1.0);
        assert!(read(None, PickId::object(1)).is_none(), "control: no table, no values");
        assert!(read(Some(&table), PickId::instance(1)).is_none(), "control: no object, no values");
    }

    /// With `BLAM_TEST_H4EK`: ff82_scurve's control panel has an overlay
    /// `device:position` and a base `device:power`; Halo 4 lays the power
    /// channel, and a base at full weight replaces the pose, so every rest
    /// frame is the power clip's first; the control: without the power
    /// channel the position's frames differ.
    #[test]
    fn a_halo4_control_panel_rests_at_its_base_power_frame() {
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo4).unwrap_or_default();
        let path = "levels\\firefight\\ff82_scurve\\device_machines\\dm_scurve_controlpanel\\dm_scurve_controlpanel";
        let file = tags.join(format!("{}.device_machine", path.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H4EK", &file);
            return;
        }
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo4);
        assert!(lays_power(&source), "Halo 4 lays the power channel");
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"mach")), path: path.to_owned() };
        // Each frame as plain numbers (the transforms are not comparable).
        let frames = |power: bool| -> Vec<Vec<[f32; 8]>> {
            let clip = device_clip(&crate::host::test_host(), &source, &tag, power).expect("decodes").expect("a clip");
            let row = |t: &PreviewNodeTransform| {
                let (r, p) = (t.rotation, t.translation);
                [r[0], r[1], r[2], r[3], p[0], p[1], p[2], t.scale]
            };
            clip.1.iter().map(|frame| frame.iter().map(row).collect()).collect()
        };
        let (powered, position) = (frames(true), frames(false));
        assert_eq!(powered.len(), position.len(), "one frame per position frame");
        assert!(powered.iter().all(|frame| *frame == powered[0]), "every frame is the power clip's first");
        assert!(position.iter().any(|frame| *frame != position[0]), "control: the position clip moves");
        assert_ne!(powered[0], position[0], "the power frame differs from the position's first");
    }

    /// With `BLAM_TEST_H4EK`, through the level's own path
    /// (`halo3_level_objects` then [`halo3_device_poses`] then
    /// `Halo3LevelObjectState::of_animated`, as `halo4_compose` runs them):
    /// ff82_scurve's control panels (placed `not automatically`: created
    /// with Sapien's option, as the app's) rest with the power-laid clip's
    /// rest rows built in, and their draws read their placed power (0,
    /// initially off) where the old `functions: None` read the idle 1. The
    /// power clip's first frame is near the bind pose, so the difference
    /// from the position's rows alone is printed, not asserted (the
    /// clip-level control is [`a_halo4_control_panel_rests_at_its_base_power_frame`]).
    #[test]
    fn ff82_control_panels_rest_posed_by_power_in_the_level() {
        use crate::render::render_lights_reach::tests::kit_objects_with;
        use blam_tags::game::GameId;
        let options = blam_sim::objects::object_placement::CreationOptions { not_automatically: true, ..Default::default() };
        let Some((mut objects, source)) = kit_objects_with(GameId::Halo4, "levels\\firefight\\ff82_scurve\\ff82_scurve", None, &options) else { return };
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo4).unwrap_or_default();
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo4, &tags, &definitions);
        let panels: Vec<usize> = (0..objects.objects.len())
            .filter(|&i| objects.definition_of(i).is_some_and(|d| d.tag.path.to_ascii_lowercase().ends_with("dm_scurve_controlpanel")))
            .collect();
        assert!(!panels.is_empty(), "ff82_scurve places its control panels");
        let stored: Vec<bool> = panels.iter().map(|&i| objects.objects[i].pose.is_some()).collect();
        let mut notes = Vec::new();
        let animations = halo3_device_poses(&crate::host::test_host(), &source, &provider, &mut objects, &mut notes);
        println!("notes: {notes:?}; stored poses before: {stored:?}");
        // The table `halo4_compose` hands the object materials: an initially
        // off panel's draws read `power` 0, where the old `functions: None`
        // fell back to the idle 1 (`object_input`).
        let states = crate::render_methods::render_method_submit::Halo3LevelObjectState::of_animated(&objects, &animations);
        for &i in &panels {
            let pick = crate::render::render_instance::PickId::object(i as u32);
            let values = crate::render_methods::render_method_submit::Halo3LevelObjectState::functions_for(Some(&states), Some(pick), 0.0).expect("a device's values");
            let placed = objects.objects[i].device.expect("a device").power;
            assert_eq!(values["power"], placed, "panel {i} reads its placed power");
            println!("panel {i}: power {} (idle default {})", values["power"], blam_sim::objects::object_functions::object_input("power"));
        }
        for &i in &panels {
            let object = &objects.objects[i];
            let device = object.device.expect("a device");
            let model = &objects.models[object.model.expect("a model") as usize];
            let tag = objects.definition_of(i).expect("a definition").tag.clone();
            let ratio = device_rest_ratio(&device);
            let rows = |power: bool| {
                let clip = device_clip(&crate::host::test_host(), &source, &tag, power).expect("decodes").expect("a clip");
                DeviceAnimation::new(&model.nodes, &clip.0, &clip.1, ratio, 0.0).rows_at(0.0)
            };
            let (powered, old) = (rows(true), rows(false));
            let pose = object.pose.as_ref().expect("the rest pose is built in");
            assert_eq!(&pose[..], &powered[..], "panel {i}: the power-laid rest rows are built in");
            let most = pose.iter().zip(old.iter()).flat_map(|(a, b)| (0..4).map(move |k| (a[k] - b[k]).abs())).fold(0.0f32, f32::max);
            println!("panel {i}: power {} position {} ratio {ratio}; largest row difference from the position alone {most}", device.power, device.position);
        }
    }
}

// ---- from Baboon app/model_preview/next/games/halo3/objects.rs

// Halo 3's placed objects in a level as the renderer draws them. Owned by
// B-7.
//
// The split: the engine's object list
// (`blam_sim::objects::object_placement::{LevelObjects, LevelObject}`) is
// what the game knows of every object Sapien creates (`Level::objects`,
// E-A; 2-h3-placed §1.5, `object_placement_create`'s field application, H3
// G `0x18037867C`): its definition and model, placement and parent
// attachment, variant and the permutation each region draws, change
// colours, device rest, lighting, lightmap shadow, cubemap, its fade as
// numbers (`render::render_objects::ObjectFade`), stored pose, and the
// model variants' children. This file is the renderer's half: the instance
// table built from that list ([`Halo3LevelObjects`]: an [`ObjectInstance`]
// per object with a model, its [`RegionMask`] and [`FadeRange`] made from
// the list's numbers, attachments by instance), the meshes placed into the
// scene, the editor's single-object patch over the table, and the dead
// rest poses sampled through the object preview's player.
//
// Not done (named): corpse poses, device animations other than a turning
// gear's (`device_animation`; the rest values are kept in
// [`DeviceRest`]), the change-colour random pick, a weapon's `initially at
// rest` lift.


use blam_tags::math::matrix_math::compose;
use blam_sim::objects::object_definitions::Halo3ObjectModel;
use blam_sim::objects::object_placement::{Halo3ObjectInputs, LevelObject, LevelObjects, ObjectsLevel, SingleObjectRefusal, level_objects, single_object};
use blam_sim::objects::object_rest_pose::{halo3_dead_rest_clip, takes_dead_rest_pose};
use blam_sim::scenario::scenario::ScenarioModel;
use blam_sim::scenario::scenario_zone_state::Level;

use blam_sim::models::models::RenderModelVertex;
use blam_tags::math::real_math::unit_or_unchanged;
use crate::render::render_instance::DrawableTags;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render::render_mesh::{MeshId, MeshPart, PartKind};

use crate::render::render_scene::{ClockSortPose, InstanceMotion, Scene};
#[cfg(test)]
use blam_sim::geometry::geometry_sampling::Sh9Light;

/// The permutation each region of `object`'s model draws, as the scene's
/// mask.
pub fn region_mask(object: &LevelObject) -> RegionMask {
    RegionMask { permutations: object.permutations.clone(), instances: 0 }
}

/// The level's objects as the renderer holds them: the engine's object list
/// (which it derefs to) and the instance table built from it.
#[derive(Clone, Default)]
pub struct Halo3LevelObjects {
    pub list: LevelObjects,
    /// Per object of `list`, its index in [`Self::instances`] (the objects
    /// with a model).
    pub instance_of: Vec<Option<u32>>,
    /// The drawn objects, as the scene holds them; `ObjectId`s in
    /// `attachments` and `ModelId`s index this table.
    pub instances: Vec<ObjectInstance>,
}

impl std::ops::Deref for Halo3LevelObjects {
    type Target = LevelObjects;
    fn deref(&self) -> &LevelObjects {
        &self.list
    }
}

impl std::ops::DerefMut for Halo3LevelObjects {
    fn deref_mut(&mut self) -> &mut LevelObjects {
        &mut self.list
    }
}

/// Object `index`'s drawn record: its model under its region mask, at its
/// transform, lit by its light, picked as itself, faded by its fade.
fn object_instance(index: u32, object: &LevelObject, model: u32) -> ObjectInstance {
    ObjectInstance {
        model: ModelId(model),
        transform: object.transform,
        pose: None,
        regions: region_mask(object),
        change_colors: object.change_colors,
        functions: FunctionSlot::default(),
        lighting: ObjectLighting::Probe(object.light),
        attachments: Vec::new(),
        pick: PickId::object(index),
        sphere: object.sphere,
        fade: FadeRange::of_object(object.fade),
    }
}

impl Halo3LevelObjects {
    /// The instance table of `list`: an [`ObjectInstance`] per object with a
    /// model, in object order, each drawn child listed among its drawn
    /// parent's attachments (in object order).
    pub fn from_list(list: LevelObjects) -> Self {
        let mut instance_of = Vec::with_capacity(list.objects.len());
        let mut instances: Vec<ObjectInstance> = Vec::new();
        for (index, object) in list.objects.iter().enumerate() {
            instance_of.push(object.model.map(|model| {
                instances.push(object_instance(index as u32, object, model));
                (instances.len() - 1) as u32
            }));
        }
        for (index, object) in list.objects.iter().enumerate() {
            if let (Some(parent), Some(child)) = (object.parent, instance_of[index])
                && let Some(parent_instance) = instance_of[parent as usize]
            {
                instances[parent_instance as usize].attachments.push(ObjectId(child));
            }
        }
        Self { list, instance_of, instances }
    }

    /// Move the edited objects ([`LevelObjects::follow`]) and their drawn
    /// records.
    pub fn follow(&mut self, edits: &blam_sim::objects::object_edits::ObjectEdits) {
        self.list.follow(edits);
        for index in edits.objects() {
            let slot = self.instance(index as usize);
            if let (Some(object), Some(instance)) = (self.list.objects.get(index as usize), slot.and_then(|slot| self.instances.get_mut(slot as usize))) {
                instance.transform = object.transform;
                instance.sphere = object.sphere;
                if let Some(root) = self.list.fade_move(index, edits) {
                    instance.fade = instance.fade.moved(&root.0);
                }
            }
        }
    }

    /// Take the objects `family` as `built` has them, a table of the same
    /// objects in which an edit built them again.
    pub fn take_family(&mut self, built: &Self, family: &[u32]) {
        self.list.splice(&built.list, family);
        for &index in family {
            let slot = self.instance(index as usize).map(|slot| slot as usize);
            if let Some((from, to)) = slot.and_then(|slot| built.instances.get(slot).zip(self.instances.get_mut(slot))) {
                to.clone_from(from);
            }
        }
    }

    /// Object `index`'s slot in [`Self::instances`], if it is drawn.
    pub fn instance(&self, index: usize) -> Option<u32> {
        self.instance_of.get(index).copied().flatten()
    }

    /// Append `object` (attached to nothing) with its instance when it has a
    /// model; its index.
    pub fn push_object(&mut self, object: LevelObject) -> u32 {
        let index = self.list.objects.len() as u32;
        self.instance_of.resize(index as usize, None);
        self.instance_of.push(object.model.map(|model| {
            self.instances.push(object_instance(index, &object, model));
            (self.instances.len() - 1) as u32
        }));
        self.list.objects.push(object);
        index
    }
}

/// Every object Sapien creates in `level`, as the renderer draws it.
pub fn halo3_level_objects(level: &Level, inputs: &Halo3ObjectInputs<'_>, p: &BackendTags) -> Halo3LevelObjects {
    Halo3LevelObjects::from_list(level_objects(level, inputs, p))
}

// ---------------------------------------------------------------------------
// One placement's objects alone (P3-F2: the edit's live patch)

/// One placement's objects, built alone ([`halo3_single_object`]): the
/// engine's [`single_object`] list with its instance table, which holds the
/// family's drawn objects only (local indices; [`Self::instance_slots`] maps
/// them).
#[derive(Clone)]
pub struct Halo3SingleObject {
    pub objects: Halo3LevelObjects,
    /// The placement's own object, `None` when it is not created (then the
    /// family is empty).
    // Read by the tests (the editor's builder takes the family).
    pub object: Option<u32>,
    /// The rebuilt objects, ascending (`SingleObject::family`).
    pub family: Vec<u32>,
}

impl Halo3SingleObject {
    /// For each of `self.objects.instances`: the slot of `full.instances`
    /// its object already holds (`u32::MAX` where it holds none).
    pub fn instance_slots(&self, full: &Halo3LevelObjects) -> Vec<u32> {
        let mut slots = vec![u32::MAX; self.objects.instances.len()];
        for &index in &self.family {
            if let Some(local) = self.objects.instance(index as usize)
                && let Some(slot) = full.instance(index as usize)
                && let Some(to) = slots.get_mut(local as usize)
            {
                *to = slot;
            }
        }
        slots
    }

    /// Write the family into `full`, the table this was built against: the
    /// list's records, lights, variant children and new tags
    /// (`LevelObjects::splice`), each drawn object's [`ObjectInstance`]
    /// into its slot (attachments in `full`'s slots), a parent outside the
    /// family attaching its family children as the edit left them (in
    /// object order, as the full build attaches). `full` then holds what
    /// [`halo3_level_objects`] gives for the edited level (warnings aside).
    pub fn splice_into(&self, full: &mut Halo3LevelObjects) {
        let slots = self.instance_slots(full);
        let family_slots: std::collections::HashSet<u32> = slots.iter().copied().filter(|&s| s != u32::MAX).collect();
        full.list.splice(&self.objects.list, &self.family);
        for (local, instance) in self.objects.instances.iter().enumerate() {
            let Some(to) = slots.get(local).and_then(|&slot| full.instances.get_mut(slot as usize)) else { continue };
            let mut instance = instance.clone();
            for attachment in &mut instance.attachments {
                attachment.0 = slots.get(attachment.0 as usize).copied().unwrap_or(attachment.0);
            }
            *to = instance;
        }
        for (slot, instance) in full.instances.iter_mut().enumerate() {
            if !family_slots.contains(&(slot as u32)) {
                instance.attachments.retain(|a| !family_slots.contains(&a.0));
            }
        }
        for &index in &self.family {
            let Some(object) = full.objects.get(index as usize) else { continue };
            let (Some(parent), Some(child)) = (object.parent, full.instance(index as usize)) else { continue };
            if self.family.binary_search(&parent).is_ok() {
                continue;
            }
            let Some(parent_instance) = full.instance(parent as usize) else { continue };
            if let Some(instance) = full.instances.get_mut(parent_instance as usize) {
                let at = instance.attachments.partition_point(|a| a.0 < child);
                instance.attachments.insert(at, ObjectId(child));
            }
        }
    }
}

/// Object `index` and every object whose `parent` chain reaches it (placed
/// children and model variant children), ascending: what moves with it.
#[cfg(test)]
pub fn halo3_object_family(objects: &Halo3LevelObjects, index: u32) -> Vec<u32> {
    blam_sim::objects::object_placement::object_family(objects, index)
}

/// [`halo3_level_objects`] reading definitions and models from `cache`
/// first (the loaded table): the objects-layer rebuild.
#[cfg(test)]
pub fn halo3_level_objects_cached(level: &Level, inputs: &Halo3ObjectInputs<'_>, cache: &Halo3LevelObjects, p: &BackendTags) -> Halo3LevelObjects {
    Halo3LevelObjects::from_list(blam_sim::objects::object_placement::level_objects_cached(level, inputs, cache, p))
}

/// Placement `placement`'s objects built alone against `seed` (the
/// engine's [`single_object`]), with the family's instance table.
pub fn halo3_single_object(
    edited: ObjectsLevel<'_>,
    inputs: &Halo3ObjectInputs<'_>,
    placement: u32,
    seed: &Halo3LevelObjects,
    p: &BackendTags,
) -> Result<Halo3SingleObject, SingleObjectRefusal> {
    let single = single_object(edited, inputs, placement, seed, p)?;
    Ok(Halo3SingleObject { objects: Halo3LevelObjects::from_list(single.objects), object: single.object, family: single.family })
}


/// Each placed-dead biped without a stored pose posed in
/// [`halo3_dead_rest_clip`], sampled through the object preview's player
/// (`games::halo2::rest_pose::rest_skinning`: the graph's search, the
/// decode, the clip's solvers) from the biped's definition, once per
/// definition. What cannot be posed keeps the default pose, noted.
pub fn halo3_dead_rest_poses(host: &crate::host::Host, source: &blam_tags::tag_file_backends::TagSource, game: blam_tags::game::GameId, m: &ScenarioModel, objects: &mut Halo3LevelObjects, notes: &mut Vec<String>) {
    let placed_dead = |object: &LevelObject| m.placements.get(object.placement as usize).is_some_and(|p| p.flags.dead && p.parent.is_none());
    let wanted: Vec<usize> = (0..objects.objects.len()).filter(|&i| takes_dead_rest_pose(game, placed_dead(&objects.objects[i]), &objects.objects[i])).collect();
    if wanted.is_empty() {
        return;
    }
    let Some(definitions) = source.definitions_root() else { return };
    let names = match blam_tags::tag_file_backends::single_tag_file_backend::game_group_names(definitions, blam_tags::game::GameId::Halo3) {
        Ok(names) => names,
        Err(error) => {
            notes.push(format!("dead rest poses: tag names: {error}"));
            return;
        }
    };
    let rest = halo3_dead_rest_clip();
    let mut by_definition: HashMap<String, Option<Arc<[[f32; 4]]>>> = HashMap::new();
    for index in wanted {
        let Some(definition) = objects.objects[index].definition.and_then(|d| objects.definitions.get(d as usize)) else { continue };
        let tag_ref = definition.tag.clone();
        let rows = by_definition
            .entry(tag_ref.path.to_ascii_lowercase())
            .or_insert_with(|| {
                let made = dead_rest_rows(host, source, &names, &tag_ref, &rest);
                match made {
                    Ok(rows) => Some(Arc::from(rows)),
                    Err(why) => {
                        notes.push(format!("dead rest pose: {}: {why}", tag_ref.path));
                        None
                    }
                }
            })
            .clone();
        objects.objects[index].pose = rows;
    }
}

/// The object preview's entry for the definition `definition` (group tag
/// `group_tag`) in `source`'s loose kit.
pub fn loose_definition_entry(source: &blam_tags::tag_file_backends::TagSource, definition: &TagReference, group_tag: [u8; 4]) -> Result<blam_tags::tag_file_backends::TagEntry, String> {
    use blam_tags::tag_file_backends::TagEntry;
    use blam_tags::tag_file_backends::TagEntryLocation;
    use blam_tags::tag_file_backends::intern_group_name;
    let root = source.loose_root().ok_or("not a loose kit")?;
    let key = format!("{}.{}", definition.path, blam_sim::tag_files::reference_group_name(definition));
    Ok(TagEntry {
        display_path: key.clone(),
        group_tag: u32::from_be_bytes(group_tag),
        group_name: Some(intern_group_name(blam_sim::tag_files::reference_group_name(definition))),
        location: TagEntryLocation::LooseFile(root.join(key.replace('\\', "/"))),
        key,
    })
}

/// The skinning rows (object space, three a render-model node) of the biped
/// `definition` in `rest`, through the object preview's player.
pub fn dead_rest_rows(
    host: &crate::host::Host,
    source: &blam_tags::tag_file_backends::TagSource,
    names: &blam_tags::text::TagNameIndex,
    definition: &TagReference,
    rest: &blam_sim::objects::object_rest_pose_halo2::Halo2RestPose,
) -> Result<Vec<[f32; 4]>, String> {
    let tag = host.read_tag(source, &definition.path, blam_sim::tag_files::reference_group_name(definition), *b"bipd").map_err(|e| format!("{e:#}"))?;
    let entry = loose_definition_entry(source, definition, *b"bipd")?;
    let data = host.load_object(&tag, &entry, names, source, &blam_sim::tag_files::object_load::ObjectLoadSettings::default())?;
    let variant = data.object().default_variant_index();
    Ok(host.rest_skinning(source, &entry, &tag, data.as_ref(), variant, rest)?.rows)
}


/// The region of a cloth's own model (`cloth::cloth_only_preview`).
const CLOTH_REGION: &str = blam_sim::objects::cloth::CLOTH_ONLY_REGION;

/// What [`halo3_place_object_meshes`] added to a scene.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlacedObjects {
    /// `Scene::objects` index of [`Halo3LevelObjects::instances`]`[0]`.
    pub first_object: u32,
    /// `Scene::instances` added, in order.
    pub instances: std::ops::Range<u32>,
    /// Distinct (model, regions) pairs built.
    pub builds: usize,
    /// Objects whose builder gave no mesh.
    pub empty: usize,
    /// Each placed cloth's mesh of its own ([`PlacedCloth`]).
    pub cloth: Vec<PlacedCloth>,
}

/// A placed object's cloth, meshed for it alone (each placement steps its
/// own sheet: `effects::cloth::LevelCloth`).
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedCloth {
    /// Its object's index in [`Halo3LevelObjects::objects`](blam_sim::objects::object_placement::LevelObjects::objects).
    pub object: u32,
    pub mesh: MeshId,
    /// The object tag whose cloth it is.
    pub tag: TagReference,
    /// The placement's stored pose, which the pins follow.
    pub pose: Option<Arc<[[f32; 4]]>>,
}

impl Eq for PlacedCloth {}

/// Meshes built, by model and region mask.
type BuiltMeshes = HashMap<(u32, Vec<Option<u16>>, u128), Vec<(MeshId, [f32; 12])>>;

/// `vertices` (the preview's, naming the skeleton's nodes) skinned on the
/// CPU by `rows` (three a node, object space), as the games' skinned vertex
/// shaders blend them: the position by `Σ wᵢ Mᵢ`, the normal, tangent and
/// binormal by its rotation part, renormalised. The posed vertices carry no
/// weights, so every game's skinned layout puts them on its spare node
/// (identity): the pose is in the vertices, for every reader of them (the
/// draw, the shadow mirror, picking). An unweighted vertex, or a node past
/// `rows`, takes the identity.
pub fn pose_preview_vertices(vertices: &[RenderModelVertex], rows: &[[f32; 4]]) -> Vec<RenderModelVertex> {
    vertices
        .iter()
        .map(|vertex| {
            let mut m = [[0.0f32; 4]; 3];
            let mut total = 0.0;
            for (index, weight) in vertex.node_indices.iter().zip(vertex.node_weights) {
                if weight <= 0.0 {
                    continue;
                }
                let node = index.max(0.0) as usize;
                let block: [[f32; 4]; 3] = if node * 3 + 2 < rows.len() {
                    [rows[node * 3], rows[node * 3 + 1], rows[node * 3 + 2]]
                } else {
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
                };
                for r in 0..3 {
                    for c in 0..4 {
                        m[r][c] += weight * block[r][c];
                    }
                }
                total += weight;
            }
            if total <= 0.0 {
                return *vertex;
            }
            let p = vertex.position;
            let turn = |v: [f32; 3]| unit_or_unchanged(std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]));
            RenderModelVertex {
                position: std::array::from_fn(|r| m[r][0] * p[0] + m[r][1] * p[1] + m[r][2] * p[2] + m[r][3]),
                normal: turn(vertex.normal),
                tangent: turn(vertex.tangent),
                binormal: turn(vertex.binormal),
                node_indices: [0.0; 4],
                node_weights: [0.0; 4],
                ..*vertex
            }
        })
        .collect()
}

/// The bounds of `vertices`' positions; `fallback` when there are none.
pub fn preview_vertex_bounds(vertices: &[RenderModelVertex], fallback: ([f32; 3], [f32; 3])) -> ([f32; 3], [f32; 3]) {
    if vertices.is_empty() {
        return fallback;
    }
    let mut bounds = ([f32::MAX; 3], [f32::MIN; 3]);
    for vertex in vertices {
        for k in 0..3 {
            bounds.0[k] = bounds.0[k].min(vertex.position[k]);
            bounds.1[k] = bounds.1[k].max(vertex.position[k]);
        }
    }
    bounds
}

/// B-5's builder: push the meshes (and their materials) of a render model
/// under a region mask into the scene, returning each mesh with its
/// default-pose node frame (object space).
pub type ObjectMeshes<'a> = dyn FnMut(&mut Scene, &Halo3ObjectModel, &RegionMask, Option<&[[f32; 4]]>) -> Vec<(MeshId, [f32; 12])> + 'a;

/// Put the objects into `scene`: their [`ObjectInstance`]s into
/// `scene.objects`, and an `OBJECT`-tagged [`Instance`] per mesh the
/// builder gives (once per distinct model and region mask), placed at
/// `object ∘ node`, lit by the object's light (`InstanceLighting::Probe`),
/// with its cubemap, cluster and fade.
pub fn halo3_place_object_meshes(scene: &mut Scene, objects: &Halo3LevelObjects, meshes: &mut ObjectMeshes<'_>) -> PlacedObjects {
    halo3_place_object_meshes_except(scene, objects, &[], meshes)
}

/// [`halo3_place_object_meshes`] without meshing the objects `left_out`
/// names (indices into [`Halo3LevelObjects::objects`](blam_sim::objects::object_placement::LevelObjects::objects)): Halo 3's sky
/// children, which `sky::place_sky_objects` meshes with their sky. Every
/// [`ObjectInstance`] is still listed, so `Scene::objects` keeps its order.
pub fn halo3_place_object_meshes_except(scene: &mut Scene, objects: &Halo3LevelObjects, left_out: &[u32], meshes: &mut ObjectMeshes<'_>) -> PlacedObjects {
    let first_object = scene.objects.len() as u32;
    let first_instance = scene.instances.len() as u32;
    let mut built: BuiltMeshes = HashMap::new();
    let mut empty = 0;
    let mut cloth = Vec::new();
    for (index, object) in objects.objects.iter().enumerate() {
        if left_out.contains(&(index as u32)) {
            continue;
        }
        let (Some(instance), Some(model)) = (objects.instance(index), object.model) else { continue };
        let regions = RegionMask { instances: objects.chosen_instances(index), ..region_mask(object) };
        let Some(model_data) = objects.models.get(model as usize) else { continue };
        // A stored pose is built into a mesh of the object's own
        // ([`pose_preview_vertices`]); the rest share one per model and mask.
        let pieces = match &object.pose {
            Some(rows) => meshes(scene, model_data, &regions, Some(rows)),
            None => {
                let key = (model, object.permutations.clone(), regions.instances);
                built.entry(key).or_insert_with(|| meshes(scene, model_data, &regions, None)).clone()
            }
        };
        if pieces.is_empty() {
            empty += 1;
        }
        // Its cloth, in a mesh of its own (a pose, even none, builds one).
        let definition = object.definition.and_then(|d| objects.definitions.get(d as usize)).filter(|d| d.cloth);
        let cloth_pieces = match definition {
            Some(definition) => {
                let model = Halo3ObjectModel {
                    render_model: crate::objects::cloth::cloth_model_path(blam_sim::tag_files::reference_group_name(&definition.tag), &definition.tag.path),
                    regions: vec![(CLOTH_REGION.to_owned(), vec![CLOTH_REGION.to_owned()])],
                    ..Halo3ObjectModel::default()
                };
                let pieces = meshes(scene, &model, &RegionMask::default(), Some(object.pose.as_deref().unwrap_or(&[])));
                cloth.extend(pieces.iter().map(|&(mesh, _)| PlacedCloth { object: index as u32, mesh, tag: definition.tag.clone(), pose: object.pose.clone() }));
                pieces
            }
            None => Vec::new(),
        };
        for (mesh, node) in pieces.into_iter().chain(cloth_pieces) {
            scene.instances.push(Instance {
                mesh,
                transform: compose(&object.transform, &node),
                lighting: InstanceLighting::Probe(object.light),
                cubemap: object.cubemap.map(|c| c.bitmap_index),
                fade: FadeRange::of_object(object.fade),
                cluster: object.cluster,
                tags: DrawableTags::OBJECT,
                pick: objects.instances[instance as usize].pick,
            });
        }
    }
    scene.objects.extend(objects.instances.iter().cloned().map(|mut o| {
        for a in &mut o.attachments {
            a.0 += first_object;
        }
        o
    }));
    PlacedObjects { first_object, instances: first_instance..scene.instances.len() as u32, builds: built.len(), empty, cloth }
}

// ---------------------------------------------------------------------------
// One object's lighting (P3-F2)

/// What Halo 3's and ODST's object lighting reads, loaded once, so one
/// moved object can be sampled again: the assembly's sampler and inputs
/// (`halo3_level_assembly_with` / `odst_level_assembly_with` load and drop
/// them), and the same per-object rule it maps over `Level::objects`
/// (`object_lighting_traced`, Ares `object_lights.cpp:178`; ODST's
/// `odst_object_lighting_traced`).
#[cfg(test)]
pub struct Halo3ObjectLightingContext {
    sampling: blam_sim::geometry::geometry_sampling::LevelSampling,
    inputs: blam_sim::render::render_objects_static_lighting::ObjectLightingInputs,
    odst: bool,
    /// What did not load.
    pub warnings: Vec<String>,
}

#[cfg(test)]
impl Halo3ObjectLightingContext {
    /// The sampler (the assembly's default options) and the inputs of `level`.
    #[cfg(test)]
    pub fn load(level: &Level, p: &BackendTags) -> Self {
        use blam_sim::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
        let sampling = level_sampling_load(p, level, SamplingOptions::default());
        let inputs = blam_sim::render::render_objects_static_lighting::object_lighting_inputs_load(p, level);
        let mut warnings = sampling.warnings.clone();
        warnings.extend_from_slice(&inputs.warnings);
        Self { sampling, inputs, odst: level.scenario.game == blam_tags::game::GameId::Halo3Odst, warnings }
    }

    /// Created object `created`'s sample, as the assembly gives it.
    #[cfg(test)]
    pub fn sample(&self, level: &Level, created: u32) -> Option<Sh9Light> {
        let object = level.objects.get(created as usize)?;
        let (light, _) = if self.odst {
            blam_sim::render::render_objects_static_lighting_odst::odst_object_lighting_traced(level, &self.sampling, &self.inputs, object)
        } else {
            blam_sim::render::render_objects_static_lighting::object_lighting_traced(level, &self.sampling, &self.inputs, object)
        };
        Some(light)
    }
}

#[cfg(test)]
mod tests_objects {
    use super::*;
    
    use blam_tags::math::real_math::*;
    use blam_sim::objects::object_definitions::*;
    use blam_sim::objects::object_placement::*;
    
    
    
    use blam_sim::render::render_objects_static_lighting::*;
    
    
    
    

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-4)
    }

    /// With the Reach kit: an instance placement rides its node
    /// (`render_object_instances`, M haloreach.dll `sub_18029A238`: the
    /// node's skinning matrix times the placement). Posed with one node
    /// turned and moved, the vertices of the placements on that node take
    /// that motion from where they stand at rest, and a placement on another
    /// node stays. The marine has no node maps; the spartans have them, and
    /// read through the postprocess's `node map mapping`
    /// (`reach_instance_placement_node`) each placement follows its own node.
    #[test]
    fn kit_reach_instance_placements_follow_their_node() {
        use blam_sim::models::render_models::{reach_instance_placement_node, render_model_geometry};
        let Some(root) = blam_sim::tag_files::test_kits::kit_root(blam_tags::game::GameId::HaloReach) else { return };
        for (path, node_maps) in [("objects/characters/marine/marine.render_model", false), ("objects/characters/spartans/spartans.render_model", true)] {
            let tag = blam_tags::TagFile::read(root.join(path)).expect("the render model reads");
            let model = blam_tags::render_model::RenderModel::from_tag(&tag).expect("it parses");
            assert_eq!(model.flags.contains(blam_tags::render_model::RenderModelFlags::HasNodeMaps), node_maps, "{path}");
            assert!(!model.instance_placements.is_empty(), "{path} has placements");
            for placement in &model.instance_placements {
                assert_eq!(reach_instance_placement_node(&tag, &model, placement.node_index), Some(placement.node_index), "{path}: {}", placement.name);
            }
            let loaded = render_model_geometry(&tag, Some(blam_tags::game::GameId::HaloReach)).expect("it loads");
            // Each placement's vertices, by its batch.
            let vertices_of = |placement: usize| -> Vec<usize> {
                let mut out: Vec<usize> = loaded
                    .instances
                    .batches
                    .iter()
                    .filter(|(_, p)| **p == placement)
                    .flat_map(|(batch, _)| {
                        let batch = &loaded.batches[*batch];
                        loaded.indices[batch.index_start as usize..(batch.index_start + batch.index_count) as usize].iter().map(|&i| i as usize)
                    })
                    .collect();
                out.sort_unstable();
                out.dedup();
                out
            };
            let node_of = |placement: usize| model.instance_placements[placement].node_index as usize;
            let moved = (0..model.instance_placements.len()).find(|&p| node_of(p) != 0 && !vertices_of(p).is_empty()).expect("a placement off the root");
            let still = (0..model.instance_placements.len()).find(|&p| node_of(p) != node_of(moved) && !vertices_of(p).is_empty()).expect("a placement on another node");
            let node = node_of(moved);
            // Every node at rest but `node`: a quarter turn about z and a step.
            let mut rows: Vec<[f32; 4]> = (0..loaded.nodes.len().max(node + 1)).flat_map(|_| [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]).collect();
            rows[node * 3..node * 3 + 3].copy_from_slice(&[[0.0, -1.0, 0.0, 0.5], [1.0, 0.0, 0.0, -0.25], [0.0, 0.0, 1.0, 2.0]]);
            let posed = super::pose_preview_vertices(&loaded.vertices, &rows);
            for v in vertices_of(moved) {
                let [x, y, z] = loaded.vertices[v].position;
                assert!(close(posed[v].position, [-y + 0.5, x - 0.25, z + 2.0]), "{path}: placement {moved} on node {node} follows it");
            }
            for v in vertices_of(still) {
                assert!(close(posed[v].position, loaded.vertices[v].position), "control, {path}: placement {still} on node {} stays", node_of(still));
            }
        }
    }

    /// Where a lens flare part of an effect attached at marker `fx` lands
    /// (`PartPlace::level_frames`), on an object turned to (−y, −x, −z)
    /// at (10, 20, 30), the part pitched 65° on its location:
    /// - at `up` in Halo 3: the frame `effect_marker_list_get_marker`
    ///   (halo3.dll 0x18014FE30) builds in the object's space, up its −y,
    ///   which the placement makes the world's +x: forward (0.91, 0, 0.42),
    ///   at the object's origin;
    /// - at `up` in Halo 4: the world's frame (MCC sapien 0x140645570), up
    ///   +y: forward (0, 0.91, 0.42);
    /// - world-oriented at `fx`: the marker's place, the world's axes:
    ///   forward (0.42, 0, 0.91);
    /// - `replace` is the attachment's marker;
    /// - each marker of its location's name makes one, 16 at most; a name no
    ///   marker has makes none, but for `root`.
    ///
    /// Control: at `fx` it turns with the object: forward (−0.42, 0, −0.91),
    /// at the marker's world place (8, 19, 27).
    #[test]
    fn effect_flare_parts_land_where_the_game_makes_them() {
        use blam_sim::effects::effects::PartPlace;
        use blam_tags::game::GameId;
        let to_world = [0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 10.0, 20.0, 30.0];
        // Forward along the object's +y, up its +z, at (1, 2, 3).
        let marker = |group: &str, x: f32| ModelMarker { group: group.into(), region: None, permutation: None, frame: [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, x, 2.0, 3.0] };
        let mut markers = vec![marker("fx", 1.0)];
        markers.extend((0..20).map(|x| marker("strip", x as f32)));
        let objects = Halo3LevelObjects::from_list(LevelObjects {
            objects: vec![test_placed_object(0, "", to_world)],
            models: vec![Halo3ObjectModel { markers, ..Default::default() }],
            ..Default::default()
        });
        let pitch = 65f32.to_radians();
        let (s, c) = pitch.sin_cos();
        let sim = |game| crate::host::render_sim_rules(Some(game));
        let places = |marker: &str, world_oriented: bool, game| {
            let part = PartPlace { marker: marker.into(), placement: ([0.0; 3], 0.0, pitch), world_oriented };
            part.level_frames(&objects, 0, "fx", sim(game)).iter().map(|place| (place.position, place.axes[0])).collect::<Vec<_>>()
        };
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(places("strip", false, game).len(), 16, "{game:?}: one for each marker of the name, 16 at most");
            assert!(places("lost", false, game).is_empty(), "{game:?}: no marker answers, the attachment's own neither");
            assert!(places("", false, game).is_empty(), "{game:?}: a location with no name");
            let root = places("root", false, game);
            assert_eq!(root.len(), 1, "{game:?}: the object's own origin");
            assert!(close(root[0].0, [10.0, 20.0, 30.0]), "{game:?}: {root:?}");
        }
        let place = |marker: &str, world_oriented: bool, game| {
            let found = places(marker, world_oriented, game);
            assert_eq!(found.len(), 1, "{marker} in {game:?}");
            found[0]
        };
        let (at, forward) = place("up", false, GameId::Halo3);
        assert!(close(at, [10.0, 20.0, 30.0]) && close(forward, [s, 0.0, c]), "{at:?} {forward:?}");
        let (at, forward) = place("up", false, GameId::Halo4);
        assert!(close(at, [10.0, 20.0, 30.0]) && close(forward, [0.0, s, c]), "{at:?} {forward:?}");
        let (at, forward) = place("fx", true, GameId::Halo3);
        assert!(close(at, [8.0, 19.0, 27.0]) && close(forward, [c, 0.0, s]), "{at:?} {forward:?}");
        let (at, forward) = place("fx", false, GameId::Halo3);
        assert!(close(at, [8.0, 19.0, 27.0]) && close(forward, [-c, 0.0, -s]), "the control: {at:?} {forward:?}");
        assert_eq!(place("replace", false, GameId::Halo3), (at, forward), "replace is the attachment's marker");
    }


    /// The placement's matrix sends the definition's bounding offset where
    /// the engine's `bounding_sphere` puts the centre.
    /// H3-TOWERSHADOW: a crate storing no radius whose Havok component holds
    /// more than one rigid body takes the physics bounding sphere
    /// ([`crate_physics_spheres`]). 010_jungle's `plant_tree_palm` placed
    /// `create at rest` (nine bodies on nine nodes, ragdoll joints, so nine
    /// Havok bodies): its sphere is no longer the model's `model object data`
    /// sphere, it holds the palm's origin, and its radius stays within the
    /// tree's size. Control: riverworld's antennae mast (one body, node −1)
    /// keeps the model's sphere (radius 2.042).
    #[test]
    fn a_multi_body_crate_takes_the_physics_bounding_sphere() {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::physics::havok_broadphase_halo3::havok_bodies;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let jungle = tags.join("levels/solo/010_jungle/010_jungle.scenario");
        if !jungle.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &jungle);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        // 010_jungle's palms stand in BSPs its first zone set (`set_null`)
        // leaves out: zone set 24, `all`.
        let load = |scenario: &str, selection: Option<blam_sim::scenario::scenario_zone_sets::BspSelection>| {
            let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
            let level = level_load(&provider, scenario, selection, &CreationOptions::default()).expect("the level loads");
            let objects = halo3_level_objects(&level, &Halo3ObjectInputs::default(), &provider);
            (level, objects)
        };
        let (level, objects) = load("levels\\solo\\010_jungle\\010_jungle", Some(blam_sim::scenario::scenario_zone_sets::BspSelection::ZoneSet(24)));
        for w in objects.warnings.iter().filter(|w| w.starts_with("crate ")) {
            println!("  warning: {w}");
        }
        // Placements of the palm in the scenario, created or not.
        let placed: Vec<(usize, bool)> = level
            .scenario
            .placements
            .iter()
            .enumerate()
            .filter(|(_, p)| p.definition.as_ref().is_some_and(|d| d.path.to_ascii_lowercase().ends_with("plant_tree_palm")))
            .map(|(k, p)| (k, p.flags.create_at_rest))
            .collect();
        println!("010_jungle plant_tree_palm placements (index, create at rest): {placed:?}");
        // Created crates storing no radius whose Havok component holds more
        // than one body, placed `create at rest`.
        let multi: Vec<usize> = (0..objects.objects.len())
            .filter(|&i| {
                let o = &objects.objects[i];
                o.parent.is_none()
                    && o.kind == ObjectType::Crate
                    && objects.definition_of(i).and_then(|d| d.crate_physics.as_deref()).is_some_and(|physics| havok_bodies(&physics.model, |_| true).len() > 1)
                    && level.scenario.placements.get(o.placement as usize).is_some_and(|p| p.flags.create_at_rest)
            })
            .collect();
        for &i in &multi {
            println!("  multi-body crate {i}: {}", objects.definition_of(i).map_or("", |d| d.tag.path.as_str()));
        }
        let palms: Vec<usize> = multi.iter().copied().filter(|&i| objects.definition_of(i).is_some_and(|d| d.tag.path.to_ascii_lowercase().ends_with("plant_tree_palm"))).collect();
        for &i in &palms {
            let o = &objects.objects[i];
            let definition = objects.definition_of(i).expect("checked");
            let physics = &definition.crate_physics.as_deref().expect("a crate storing no radius reads its physics model").model;
            let bodies = havok_bodies(physics, |_| true);
            let model_sphere = world_sphere(&o.transform, Some(definition));
            let origin = [o.transform[9], o.transform[10], o.transform[11]];
            let to_origin = length(std::array::from_fn(|k| origin[k] - o.sphere.center[k]));
            println!(
                "palm {i} at {origin:?}: {} Havok bodies; physics sphere {:?} r {:.4}; model sphere {:?} r {:.4}",
                bodies.len(),
                o.sphere.center,
                o.sphere.radius,
                model_sphere.center,
                model_sphere.radius
            );
            assert_eq!(bodies.len(), 9, "nine nodes joined by ragdoll constraints make nine Havok bodies");
            assert!((o.sphere.radius - model_sphere.radius).abs() > 1e-3 || length(std::array::from_fn(|k| o.sphere.center[k] - model_sphere.center[k])) > 1e-3, "the physics sphere replaced the model's");
            assert!(to_origin < o.sphere.radius, "the sphere holds the palm's origin");
            assert!(o.sphere.radius > 0.5 && o.sphere.radius < 4.0 * model_sphere.radius.max(1.0), "radius {} within the tree's size", o.sphere.radius);
        }
        // Control: the mast's one Havok body leaves the model's sphere.
        let (_, river) = load("levels\\multi\\riverworld\\riverworld", None);
        let mast = (0..river.objects.len())
            .find(|&i| river.definition_of(i).is_some_and(|d| d.tag.path.ends_with("antennae_mast")) && river.objects[i].parent.is_none())
            .expect("riverworld places the antennae mast");
        let o = &river.objects[mast];
        let definition = river.definition_of(mast).expect("checked");
        let physics = &definition.crate_physics.as_deref().expect("the mast stores no radius").model;
        assert_eq!(havok_bodies(physics, |_| true).len(), 1, "one object-space body");
        let model_sphere = world_sphere(&o.transform, Some(definition));
        println!("mast: sphere {:?} r {:.4}", o.sphere.center, o.sphere.radius);
        assert_eq!(o.sphere, model_sphere);
        assert!((o.sphere.radius - 2.0424).abs() < 1e-3);
    }

    /// Guardian's objects: every created object but sound scenery gets a
    /// record; roots sit at their placement; drawn objects have a model and
    /// a region drawn; with stored probes as the lighting, the constants are
    /// the probes' (and differ from the default sample's somewhere).
    #[test]
    fn guardian_objects_take_their_placements_models_and_probes() {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::render::render_objects_static_lighting::stored_object_probe;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("levels/multi/guardian/guardian.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let level = level_load(&provider, "levels\\multi\\guardian\\guardian", None, &CreationOptions::default()).expect("guardian loads");
        let lighting: Vec<Sh9Light> = level.objects.iter().map(|o| stored_object_probe(&level, o).unwrap_or_else(Sh9Light::default_sample)).collect();
        let inputs = Halo3ObjectInputs { lighting: &lighting, cubemaps: &[] };
        let objects = halo3_level_objects(&level, &inputs, &provider);
        let sound = level.objects.iter().filter(|o| level.scenario.placements[o.placement as usize].kind == ObjectType::SoundScenery).count();
        let devices = objects.objects.iter().filter(|o| o.device.is_some()).count();
        let clustered = objects.objects.iter().filter(|o| o.cluster.is_some()).count();
        let casters = objects.objects.iter().filter(|o| o.casts_shadow).count();
        println!(
            "guardian: {} created ({sound} sound scenery), {} objects, {} drawn, {} definitions, {} models, {devices} devices, {clustered} in a cluster, {casters} casters, {} warnings",
            level.objects.len(),
            objects.objects.len(),
            objects.instances.len(),
            objects.definitions.len(),
            objects.models.len(),
            objects.warnings.len()
        );
        for w in objects.warnings.iter().take(5) {
            println!("  warning: {w}");
        }
        assert_eq!(objects.objects.len() - objects.variant_children.len(), level.objects.len() - sound, "each placed object, then its variant children");
        assert!(objects.variant_children.iter().all(|c| objects.objects[c.object as usize].placement == u32::MAX));
        assert!(!objects.instances.is_empty(), "guardian draws objects");
        for (i, o) in objects.objects.iter().enumerate() {
            assert!(o.transform.iter().all(|v| v.is_finite()), "object {i}");
            if o.placement == u32::MAX {
                continue;
            }
            let p = &level.scenario.placements[o.placement as usize];
            if p.parent.is_none() {
                assert!(close([o.transform[9], o.transform[10], o.transform[11]], p.position.to_array()), "a root sits at its placement");
            }
        }
        let drawn_regions = objects.instances.iter().filter(|i| i.regions.permutations.iter().any(Option::is_some)).count();
        assert!(drawn_regions * 10 >= objects.instances.len() * 9, "{drawn_regions} of {} draw a region", objects.instances.len());
        assert!(clustered * 10 >= objects.objects.len() * 8, "{clustered} of {} found a cluster", objects.objects.len());
        let mut from_probes = 0;
        for o in &objects.objects {
            let light = &objects.lights[o.light as usize];
            let root = &objects.objects[o.root as usize];
            assert_eq!(light.constants, ravi_constants(&lighting[root.created as usize], 1.0));
            if light.sample != Sh9Light::default_sample() {
                from_probes += 1;
            }
        }
        println!("guardian: {from_probes} objects lit by a stored probe");
        assert!(from_probes > 0, "the lighting must come from the inputs, not the default");
    }

    /// Riverworld (F11-OBJECTS, the user's app test): each warthog makes
    /// the turret its variant names, a vehicle at its `turret` marker, drawn
    /// as its child and lit by it; the banshee's attachments all name a
    /// scale (its antigrav light on `driver_seat_power`), so no light comes
    /// from a parked banshee, nor from any attachment naming a scale
    /// (`light_update`); the man cannon's effect attachment is on (control).
    #[test]
    fn riverworld_warthogs_carry_their_turrets_and_banshees_rest_dark() {
        use blam_sim::objects::lights::{LightSource, OBJECT_FUNCTION_TIME, halo3_level_lights};
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        use blam_tags::game::GameId;
        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let file = tags.join("levels/multi/riverworld/riverworld.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(GameId::Halo3, &tags, &definitions);
        let level = level_load(&provider, "levels\\multi\\riverworld\\riverworld", None, &CreationOptions::default()).expect("riverworld loads");
        let objects = halo3_level_objects(&level, &Halo3ObjectInputs::default(), &provider);
        let path_of = |i: usize| objects.definition_of(i).map(|d| d.tag.path.to_ascii_lowercase()).unwrap_or_default();
        let hogs: Vec<usize> = (0..objects.objects.len()).filter(|&i| path_of(i) == "objects\\vehicles\\warthog\\warthog").collect();
        println!(
            "riverworld: {} objects, {} warthogs, {} variant children: {:?}",
            objects.objects.len(),
            hogs.len(),
            objects.variant_children.len(),
            objects.variant_children.iter().map(|c| path_of(c.object as usize)).collect::<Vec<_>>()
        );
        assert!(!hogs.is_empty(), "riverworld places warthogs");
        let mut turrets = 0;
        for &hog in &hogs {
            let parent = &objects.objects[hog];
            let wants = objects.definition_of(hog).map_or(0, |d| d.variant_children(&parent.variant).len());
            let made: Vec<&VariantChild> = objects.variant_children.iter().filter(|c| c.parent as usize == hog).collect();
            assert_eq!(made.len(), wants, "warthog {hog} (variant {:?})", parent.variant);
            for c in made {
                turrets += 1;
                let child = &objects.objects[c.object as usize];
                assert!(path_of(c.object as usize).starts_with("objects\\vehicles\\warthog\\turrets\\"), "{}", path_of(c.object as usize));
                assert_eq!(child.kind, ObjectType::Vehicle);
                assert_eq!((child.parent, child.root), (Some(hog as u32), hog as u32));
                let at = objects.marker_frame(hog, "turret").expect("the warthog has its turret marker");
                assert!((0..12).all(|k| (child.transform[k] - at[k]).abs() < 1e-4), "no child marker: the turret's origin is the marker");
                assert!(length(std::array::from_fn(|k| child.transform[9 + k] - parent.transform[9 + k])) > 0.1, "the turret sits off the warthog's origin");
                let (Some(own), Some(theirs)) = (objects.instance(c.object as usize), objects.instance(hog)) else { panic!("both draw") };
                assert!(objects.instances[theirs as usize].attachments.contains(&ObjectId(own)), "drawn as the warthog's child");
                assert_eq!(objects.lights[child.light as usize].sample, objects.lights[parent.light as usize].sample, "lit by its ultimate parent");
            }
        }
        assert!(turrets > 0, "some warthog makes its turret");

        let banshee = objects.definitions.iter().find(|d| d.tag.path.eq_ignore_ascii_case("objects\\vehicles\\banshee\\banshee")).expect("riverworld places a banshee");
        let antigrav = banshee.attachments.iter().find(|a| a.kind.group == Some(u32::from_be_bytes(*b"ligh"))).expect("the banshee attaches its antigrav light");
        assert_eq!(antigrav.primary_scale, "driver_seat_power");
        assert!(banshee.attachments.iter().all(|a| !a.primary_scale.is_empty()), "every banshee attachment names a scale");
        let banshees: Vec<usize> = (0..objects.objects.len()).filter(|&i| path_of(i) == "objects\\vehicles\\banshee\\banshee").collect();
        assert!(!banshees.is_empty());
        for &b in &banshees {
            assert_eq!(objects.function_at_rest(b, "driver_seat_power", OBJECT_FUNCTION_TIME), (0.0, false), "a parked banshee's antigrav reads 0");
            assert_eq!(objects.function_at_rest(b, "alive", OBJECT_FUNCTION_TIME), (1.0, true), "control: it is alive");
        }
        let cannons: Vec<usize> = (0..objects.objects.len()).filter(|&i| path_of(i).ends_with("fx\\man_cannon\\man_cannon")).collect();
        assert!(!cannons.is_empty(), "riverworld places man cannons");
        let cannon = objects.definition_of(cannons[0]).expect("a definition");
        let effect = cannon.attachments.iter().find(|a| a.kind.group == Some(u32::from_be_bytes(*b"effe"))).expect("the man cannon attaches its effect");
        assert_eq!(objects.function_at_rest(cannons[0], &effect.primary_scale, OBJECT_FUNCTION_TIME), (1.0, true), "control: the man cannon's effect is on");

        let lights = halo3_level_lights(&level, &[], Some(&objects), &provider);
        let scaled = lights
            .lights
            .iter()
            .filter(|l| match l.source {
                LightSource::Object { object, attachment } => objects
                    .definition_of(object as usize)
                    .and_then(|d| d.attachments.get(attachment as usize))
                    .is_some_and(|a| objects.function_at_rest(object as usize, &a.primary_scale, OBJECT_FUNCTION_TIME).0 <= 0.0),
                _ => false,
            })
            .count();
        let attached = lights.lights.iter().filter(|l| matches!(l.source, LightSource::Object { .. })).count();
        println!("riverworld: {} lights, {attached} from object attachments, {scaled} of them scaled off", lights.lights.len());
        assert_eq!(scaled, 0, "a light whose primary scale reads 0 at rest gives no light");
        let banshee_lights = lights.lights.iter().filter(|l| matches!(l.source, LightSource::Object { object, .. } if banshees.contains(&(object as usize)))).count();
        assert_eq!(banshee_lights, 0, "no parked banshee lights its antigrav");
    }
}

/// P3-F2: one placement's objects built alone agree with the full build.
#[cfg(test)]
mod single_object_tests {
    use super::*;
    
    
    
    
    
    
    
    use blam_tags::game::GameId;

    /// A kit level and its provider; `None` (skipped) without the kit.
    fn kit_level(game: GameId, scenario: &str) -> Option<(Level, blam_sim::tag_files::BackendTags)> {
        use blam_sim::objects::object_placement::CreationOptions;
        use blam_sim::scenario::scenario_zone_state::level_load;
        let tags = blam_tags::test_kits::game_kit_tags(game).unwrap_or_default();
        let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
        if !file.exists() {
            blam_tags::test_kits::skip_missing(blam_tags::test_kits::kit_var(game).unwrap_or("a kit"), &file);
            return None;
        }
        let definitions = blam_tags::test_kits::definitions_root();
        let provider = blam_sim::tag_files::BackendTags::kit_folder(game, &tags, &definitions);
        let level = level_load(&provider, scenario, None, &CreationOptions::default()).unwrap_or_else(|e| panic!("{scenario}: {e:?}"));
        Some((level, provider))
    }

    /// Standoff (`bunkerworld`) parents its three satellite dishes to the
    /// sky by name, each at its own marker (`dish_00`, `dish_01`,
    /// `dish_03`; the game attaches each object at its own `parent
    /// marker`, Ares `object_placement.cpp:798`): three places in the
    /// distance. The disagreeing case: the sky's marker frames differ, so
    /// one frame per sky would have stacked them.
    #[test]
    fn standoffs_dishes_stand_at_their_own_sky_markers() {
        let Some((level, provider)) = kit_level(GameId::Halo3, "levels\\dlc\\bunkerworld\\bunkerworld") else { return };
        let objects = halo3_level_objects(&level, &Halo3ObjectInputs::default(), &provider);
        let dishes: Vec<&LevelObject> = objects
            .objects
            .iter()
            .filter(|o| {
                level.scenario.placements.get(o.placement as usize).and_then(|p| p.definition.as_ref()).is_some_and(|d| d.path.contains("bunkerworld\\sky\\dish\\"))
            })
            .collect();
        assert_eq!(dishes.len(), 3, "three dishes");
        let at: Vec<[f32; 3]> = dishes.iter().map(|o| [o.transform[9], o.transform[10], o.transform[11]]).collect();
        for i in 0..3 {
            for j in i + 1..3 {
                let d = ((at[i][0] - at[j][0]).powi(2) + (at[i][1] - at[j][1]).powi(2)).sqrt();
                assert!(d > 100.0, "dishes {i} and {j} stand apart: {at:?}");
            }
        }
    }

    /// A record without its instance slot (local in a single build).
    fn record(o: &LevelObject) -> String {
        format!("{o:?}")
    }

    /// Every family object of `single` equals `full`'s (record, light, and
    /// drawn instance with its attachments in `full`'s slots); every other
    /// object is inert; the instances are the family's drawn ones. The
    /// family's size.
    fn check_family(single: &Halo3SingleObject, full: &Halo3LevelObjects) -> usize {
        assert_eq!(single.objects.objects.len(), full.objects.len(), "shaped as the loaded table");
        let slots = single.instance_slots(full);
        for &f in &single.family {
            let (ours, theirs) = (&single.objects.objects[f as usize], &full.objects[f as usize]);
            assert_eq!(record(ours), record(theirs), "object {f}");
            assert_eq!(single.objects.lights[ours.light as usize], full.lights[theirs.light as usize], "object {f}'s light");
            assert_eq!(ours.model.is_some(), theirs.model.is_some(), "object {f} draws in both or neither");
            if let (Some(k), Some(slot)) = (single.objects.instance(f as usize), full.instance(f as usize)) {
                assert_eq!(slots[k as usize], slot);
                let mut instance = single.objects.instances[k as usize].clone();
                for a in &mut instance.attachments {
                    a.0 = slots[a.0 as usize];
                }
                assert_eq!(format!("{instance:?}"), format!("{:?}", full.instances[slot as usize]), "object {f}'s instance");
            }
        }
        for (i, o) in single.objects.objects.iter().enumerate() {
            if single.family.binary_search(&(i as u32)).is_err() {
                assert!(o.definition.is_none() && o.model.is_none() && single.objects.instance(i).is_none(), "object {i} is inert");
            }
        }
        let drawn = single.family.iter().filter(|&&f| single.objects.objects[f as usize].model.is_some()).count();
        assert_eq!(single.objects.instances.len(), drawn, "only the family's drawn objects");
        single.family.len()
    }

    /// Up to 96 placements of `scenario` (those with children first), each
    /// built alone, agree with the full build; another placement's build
    /// leaves this one inert and draws elsewhere (must disagree).
    fn single_builds_agree(game: GameId, scenario: &str) {
        let Some((level, provider)) = kit_level(game, scenario) else { return };
        let inputs = Halo3ObjectInputs::default();
        let full = halo3_level_objects(&level, &inputs, &provider);
        let placed: Vec<usize> = (0..full.objects.len()).filter(|&i| full.objects[i].created != u32::MAX).collect();
        let mut chosen: Vec<usize> = placed.iter().copied().filter(|&i| halo3_object_family(&full, i as u32).len() > 1).take(32).collect();
        chosen.extend(placed.iter().copied().step_by((placed.len() / 64).max(1)).take(64));
        chosen.sort_unstable();
        chosen.dedup();
        let (mut families, mut members) = (0, 0);
        for &i in &chosen {
            let single = halo3_single_object(ObjectsLevel::of(&level), &inputs, full.objects[i].placement, &full, &provider).unwrap_or_else(|e| panic!("{scenario} object {i}: {e}"));
            assert_eq!(single.object, Some(i as u32));
            assert_eq!(single.family, halo3_object_family(&full, i as u32), "object {i}: the family is what moves with it");
            members += check_family(&single, &full);
            families += usize::from(single.family.len() > 1);
        }
        println!("{scenario}: {} objects, {} placed, {} built alone ({members} family objects, {families} with children)", full.objects.len(), placed.len(), chosen.len());
        assert!(!chosen.is_empty(), "{scenario} places objects");

        let drawn: Vec<usize> = placed.iter().copied().filter(|&i| full.objects[i].model.is_some()).collect();
        let a = drawn[0];
        let a_transform = full.instances[full.instance(a).expect("draws") as usize].transform;
        let b = drawn
            .iter()
            .copied()
            .find(|&b| !halo3_object_family(&full, b as u32).contains(&(a as u32)) && full.objects[b].transform != full.objects[a].transform)
            .expect("two drawn objects apart");
        let theirs = halo3_single_object(ObjectsLevel::of(&level), &inputs, full.objects[b].placement, &full, &provider).expect("builds");
        assert!(theirs.objects.objects[a].model.is_none() && theirs.objects.objects[a].definition.is_none(), "another placement's build leaves this one inert");
        let k = theirs.objects.instance(b).expect("b draws");
        assert_ne!(theirs.objects.instances[k as usize].transform, a_transform, "another placement's build draws elsewhere");
    }

    #[test]
    fn halo3_single_builds_agree_with_the_level_build() {
        single_builds_agree(GameId::Halo3, "levels\\multi\\riverworld\\riverworld");
    }

    #[test]
    fn odst_single_builds_agree_with_the_level_build() {
        single_builds_agree(GameId::Halo3Odst, "levels\\atlas\\sc100\\sc100");
    }

    #[test]
    fn reach_single_builds_agree_with_the_level_build() {
        single_builds_agree(GameId::HaloReach, "levels\\multi\\35_island\\35_island");
    }

    #[test]
    fn halo4_single_builds_agree_with_the_level_build() {
        single_builds_agree(GameId::Halo4, "levels\\multi\\ca_warhouse\\ca_warhouse");
    }

    /// Riverworld's first warthog with a turret.
    fn warthog(full: &Halo3LevelObjects) -> usize {
        (0..full.objects.len())
            .find(|&i| {
                full.objects[i].created != u32::MAX
                    && full.definition_of(i).is_some_and(|d| d.tag.path.eq_ignore_ascii_case("objects\\vehicles\\warthog\\warthog"))
                    && full.variant_children.iter().any(|c| c.parent as usize == i)
            })
            .expect("riverworld places a warthog with its turret")
    }

    /// A warthog moved 2 wu built alone is the edited level's full build
    /// (its turret moved with it); the loaded table, spliced, is the edited
    /// level's whole table; the build is not the loaded record (must
    /// disagree).
    #[test]
    fn a_moved_warthog_builds_alone_with_its_turret_and_splices() {
        let Some((mut level, provider)) = kit_level(GameId::Halo3, "levels\\multi\\riverworld\\riverworld") else { return };
        let inputs = Halo3ObjectInputs::default();
        let seed = halo3_level_objects(&level, &inputs, &provider);
        let hog = warthog(&seed);
        let placement = seed.objects[hog].placement;
        level.scenario.placements[placement as usize].position.x += 2.0;
        let edited = halo3_level_objects(&level, &inputs, &provider);
        let single = halo3_single_object(ObjectsLevel::of(&level), &inputs, placement, &seed, &provider).expect("builds");
        let turret = seed.variant_children.iter().find(|c| c.parent as usize == hog).expect("a turret").object;
        assert!(single.family.contains(&turret), "the turret is in the warthog's family");
        check_family(&single, &edited);
        let moved = single.objects.objects[turret as usize].transform[9] - seed.objects[turret as usize].transform[9];
        assert!((moved - 2.0).abs() < 1e-3, "the turret moved with its warthog: {moved}");
        assert_ne!(record(&single.objects.objects[hog]), record(&seed.objects[hog]), "the build is not the loaded record");

        let mut spliced = seed;
        single.splice_into(&mut spliced);
        assert_eq!(spliced.objects.len(), edited.objects.len());
        for (i, (ours, theirs)) in spliced.objects.iter().zip(&edited.objects).enumerate() {
            assert_eq!(format!("{ours:?}"), format!("{theirs:?}"), "object {i} after the splice");
        }
        assert_eq!(spliced.lights, edited.lights, "the lights after the splice");
        for (k, instance) in edited.instances.iter().enumerate() {
            assert_eq!(format!("{:?}", spliced.instances[k]), format!("{instance:?}"), "instance {k} after the splice");
        }
        assert_eq!(spliced.variant_children, edited.variant_children);
    }

    /// A child given a parent joins the parent's family and sits at its
    /// origin; built alone, the child takes the parent as an ancestor; the
    /// link undone, the parent's build (against the linked table) takes the
    /// former child back to its own placement, and the splice drops it from
    /// the parent's attachments.
    #[test]
    fn a_new_parent_link_brings_the_child_into_the_family() {
        let Some((mut level, provider)) = kit_level(GameId::Halo3, "levels\\multi\\riverworld\\riverworld") else { return };
        let inputs = Halo3ObjectInputs::default();
        let original = halo3_level_objects(&level, &inputs, &provider);
        // Two drawn roots without children and apart.
        let roots: Vec<usize> = (0..original.objects.len())
            .filter(|&i| {
                let o = &original.objects[i];
                o.created != u32::MAX && o.parent.is_none() && o.model.is_some() && halo3_object_family(&original, i as u32).len() == 1
            })
            .collect();
        let (a, b) = (roots[0], *roots.iter().find(|&&b| original.objects[b].transform[9..] != original.objects[roots[0]].transform[9..]).expect("two roots apart"));
        let (pa, pb) = (original.objects[a].placement as usize, original.objects[b].placement as usize);
        let name = u16::MAX - 7;
        let (old_name, old_parent) = (level.scenario.placements[pa].name, level.scenario.placements[pb].parent.clone());
        level.scenario.placements[pa].name = Some(name);
        level.scenario.placements[pb].parent = Some(blam_sim::scenario::scenario::ParentRef { name, parent_marker: String::new(), connection_marker: String::new() });
        let linked = halo3_level_objects(&level, &inputs, &provider);
        assert_eq!(linked.objects[b].parent, Some(a as u32), "the full build links them");

        let single = halo3_single_object(ObjectsLevel::of(&level), &inputs, pa as u32, &original, &provider).expect("builds");
        assert_eq!(single.family, vec![a.min(b) as u32, a.max(b) as u32], "the new child joins the family");
        check_family(&single, &linked);
        assert_ne!(single.objects.objects[b].transform, original.objects[b].transform, "the child moved onto its parent");
        let child = halo3_single_object(ObjectsLevel::of(&level), &inputs, pb as u32, &original, &provider).expect("builds");
        assert_eq!(child.family, vec![b as u32], "the parent is an ancestor, not family");
        check_family(&child, &linked);

        level.scenario.placements[pa].name = old_name;
        level.scenario.placements[pb].parent = old_parent;
        let back = halo3_single_object(ObjectsLevel::of(&level), &inputs, pa as u32, &linked, &provider).expect("builds");
        assert!(back.family.contains(&(b as u32)), "the former child rebuilds with its former parent");
        check_family(&back, &original);
        let mut spliced = linked;
        back.splice_into(&mut spliced);
        for (i, (ours, theirs)) in spliced.objects.iter().zip(&original.objects).enumerate() {
            assert_eq!(format!("{ours:?}"), format!("{theirs:?}"), "object {i} after the splice");
        }
        for (k, instance) in original.instances.iter().enumerate() {
            assert_eq!(format!("{:?}", spliced.instances[k]), format!("{instance:?}"), "instance {k} after the splice");
        }
    }

    /// A created object removed, or a warthog's variant that makes no
    /// turret, is refused by name; the objects-layer rebuild with the
    /// loaded table as its cache is the full build.
    #[test]
    fn index_moving_edits_are_refused_and_rebuild_through_the_cache() {
        let Some((mut level, provider)) = kit_level(GameId::Halo3, "levels\\multi\\riverworld\\riverworld") else { return };
        let inputs = Halo3ObjectInputs::default();
        let seed = halo3_level_objects(&level, &inputs, &provider);
        let hog = warthog(&seed);
        let placement = seed.objects[hog].placement;
        assert!(halo3_single_object(ObjectsLevel::of(&level), &inputs, placement, &seed, &provider).is_ok(), "control: unedited, it builds");

        let seed_variant = level.scenario.placements[placement as usize].variant.clone();
        level.scenario.placements[placement as usize].variant = Some("no such variant".into());
        assert_eq!(
            halo3_single_object(ObjectsLevel::of(&level), &inputs, placement, &seed, &provider).err(),
            Some(SingleObjectRefusal::VariantChildrenChanged { object: hog as u32 })
        );
        let fresh = halo3_level_objects(&level, &inputs, &provider);
        let cached = halo3_level_objects_cached(&level, &inputs, &seed, &provider);
        assert_eq!(cached.objects.len(), fresh.objects.len());
        assert!(cached.objects.len() < seed.objects.len(), "the turret is gone");
        // By tag, not by table index: the cache keeps the turret's definition
        // the fresh build may never read.
        let by_tag = |t: &Halo3LevelObjects, i: usize| {
            let o = &t.objects[i];
            let definition = t.definition_of(i).map(|d| d.tag.path.clone());
            let model = o.model.and_then(|m| t.models.get(m as usize)).map(|m| m.render_model.clone());
            format!("{:?} {definition:?} {model:?}", LevelObject { definition: None, model: None, ..o.clone() })
        };
        for i in 0..fresh.objects.len() {
            assert_eq!(by_tag(&cached, i), by_tag(&fresh, i), "object {i}");
        }

        let at = level
            .objects
            .iter()
            .rposition(|o| level.scenario.placements[o.placement as usize].kind != ObjectType::SoundScenery)
            .expect("riverworld creates objects");
        let removed = level.objects.remove(at);
        let other = seed.objects.iter().find(|o| o.created != u32::MAX && o.created as usize != at).expect("another object").placement;
        assert_eq!(halo3_single_object(ObjectsLevel::of(&level), &inputs, other, &seed, &provider).err(), Some(SingleObjectRefusal::CreatedSetChanged));
        level.objects.insert(at, removed);
        level.scenario.placements[placement as usize].variant = seed_variant;
        assert!(halo3_single_object(ObjectsLevel::of(&level), &inputs, placement, &seed, &provider).is_ok(), "control: restored, it builds");
    }

    /// zanzibar's territory marker on the grating platform (crate,
    /// `territory_static` at (0.002, −8.03, 6.85), on instance 303 of
    /// `platform_a_10x10`, definition 88): the game's light ray tests the
    /// instance's `render bsp` (95 surfaces, parallel to the definition's
    /// `surfaces` and triangle mapping), so the hit lands inside its mapped
    /// triangle and takes that triangle's lighting. Control: the old rule
    /// (the 6-surface `collision info` shell) indexes the mapping with a shell
    /// surface, misses every triangle and reads a darker sample.
    #[test]
    fn a_light_ray_tests_an_instance_through_its_render_bsp() {
        use blam_sim::geometry::geometry_sampling::{SampleOutcome, SamplingOptions, level_sampling_load, sample};
        use blam_sim::render::render_objects_static_lighting::{object_light_rays, object_lighting_inputs_load};
        let Some((level, provider)) = kit_level(GameId::Halo3, "levels\\multi\\zanzibar\\zanzibar") else { return };
        let mut sampling = level_sampling_load(&provider, &level, SamplingOptions::default());
        let inputs = object_lighting_inputs_load(&provider, &level);
        assert!(sampling.render_only_bsps, "zanzibar does not set `use eldo-like objects lighting sampling`");
        let object = level
            .objects
            .iter()
            .find(|o| {
                let p = &level.scenario.placements[o.placement as usize];
                p.definition.as_ref().is_some_and(|d| d.path.ends_with("territory_static"))
                    && (p.position.x - 0.002).abs() < 0.05
                    && (p.position.y + 8.026).abs() < 0.05
                    && (p.position.z - 6.85).abs() < 0.05
            })
            .expect("the territory marker on the grating");
        let rays = object_light_rays(&level, &inputs, object);
        assert_eq!(rays.len(), 1, "a crate casts one ray down");
        let (start, v) = rays[0];
        let (outcome, game) = sample(&level, &sampling, start, v, true, true);
        let test = game.test.expect("a hit");
        println!("render bsp: {outcome:?} instance {:?} surface {} epsilon {} luminance {}", test.instance, test.surface, test.epsilon, game.light.luminance0());
        assert_eq!(outcome, SampleOutcome::Success);
        assert_eq!(test.instance, Some(303), "the grating platform");
        assert!(test.epsilon > -1e-4, "the hit lies in its mapped triangle");
        assert!(test.per_vertex.is_some(), "the per-vertex platform's probes");

        sampling.render_only_bsps = false;
        let (_, old) = sample(&level, &sampling, start, v, true, true);
        let old_test = old.test.expect("a hit");
        println!("collision info: instance {:?} surface {} epsilon {} luminance {}", old_test.instance, old_test.surface, old_test.epsilon, old.light.luminance0());
        assert_eq!(old_test.instance, Some(303), "control: the same instance");
        assert!(old_test.surface < 6, "control: a surface of the 6-surface shell");
        assert!(old_test.epsilon <= -1e-4, "control: the shell's surface index misses every mapped triangle");
        assert!(old.light.luminance0() < game.light.luminance0(), "control: the old rule is darker");
    }

    /// s3d_avalanche sets MCC Halo 3's `use eldo-like objects lighting
    /// sampling`, and its instance definitions leave their surface to
    /// triangle mappings empty: the teleporter by the north base (crates[7],
    /// `teleporter_2way` at (23.11, −36.45, −2.21)) casts its
    /// one ray down onto floor instance 435, whose triangle the game finds by
    /// searching the instance mesh (`geometry_sampling::eldo_instance_triangle`,
    /// halo3.dll `0x18022910B`), so it takes the floor's lightmap. Control:
    /// without the search the hit finds no triangle, the ray fails and the
    /// object falls back to the sky's probe, far brighter in that corridor.
    #[test]
    fn an_eldo_level_lights_an_object_from_the_instance_under_it() {
        use blam_sim::geometry::geometry_sampling::{SampleOutcome, SamplingOptions, level_sampling_load, sample};
        use blam_sim::render::render_objects_static_lighting::{LightingSource, object_light_rays, object_lighting_inputs_load, object_lighting_sampled};
        let Some((level, provider)) = kit_level(GameId::Halo3, "levels\\multi\\s3d_avalanche\\s3d_avalanche") else { return };
        let mut sampling = level_sampling_load(&provider, &level, SamplingOptions::default());
        let inputs = object_lighting_inputs_load(&provider, &level);
        assert!(sampling.eldo_instance_triangles, "avalanche sets `use eldo-like objects lighting sampling`");
        let object = level
            .objects
            .iter()
            .find(|o| {
                let p = &level.scenario.placements[o.placement as usize];
                p.definition.as_ref().is_some_and(|d| d.path.ends_with("teleporter_2way"))
                    && (p.position.x - 23.109).abs() < 0.05
                    && (p.position.y + 36.451).abs() < 0.05
            })
            .expect("the teleporter by the north base");
        let rays = object_light_rays(&level, &inputs, object);
        assert_eq!(rays.len(), 1, "a crate casts one ray down");
        let (start, v) = rays[0];
        let (outcome, game) = sample(&level, &sampling, start, v, true, true);
        let test = game.test.expect("a hit");
        assert_eq!(outcome, SampleOutcome::Success);
        assert_eq!(test.instance, Some(435), "the corridor floor");
        let (light, source, _) = object_lighting_sampled(&level, &sampling, &inputs, object);
        assert_eq!(source, LightingSource::Ray);

        sampling.eldo_instance_triangles = false;
        let (old_outcome, _) = sample(&level, &sampling, start, v, true, true);
        assert_eq!(old_outcome, SampleOutcome::HitButFailure, "control: the empty mapping finds no triangle");
        let (old, old_source, _) = object_lighting_sampled(&level, &sampling, &inputs, object);
        assert_eq!(old_source, LightingSource::Sky, "control: the object falls back to the sky");
        assert!(light.luminance0() * 2.0 < old.luminance0(), "control: the sky is far brighter than the corridor floor");
    }

    /// riverworld's warthog (vehicles[3]) stands on its spawn pad
    /// (scenery[119], same position). Halo 3's light rays meet objects:
    /// `lights_distant_lighting_at_point_new` (halo3.dll 0x1803AEC3C) samples
    /// with `ignore_all_objects` false and `geometry_test_vector`
    /// (0x1802289E4) then tests scenery, machines and giants (`| 0x2181`), so
    /// the warthog's one ray down meets the pad, which was lit first (the
    /// game lights in reverse creation order), and takes the pad's stored
    /// scenery probe: warm and sunlit. Controls: given no lit objects the
    /// met pad fails the ray and the warthog falls to the sky; without the
    /// objects the ray reaches the ground under the pad, in its baked shadow,
    /// the old dark sample.
    #[test]
    fn a_light_ray_meets_the_scenery_under_a_vehicle() {
        use blam_sim::physics::collision_models::ObjectCollision;
        use blam_sim::geometry::geometry_sampling::{SamplingOptions, level_sampling_load};
        use blam_sim::render::render_objects_static_lighting::{LightingSource, object_lighting_inputs_load, object_lighting_sampled, object_lighting_sampled_after, objects_lighting_sampled, stored_object_probe};
        let Some((level, provider)) = kit_level(GameId::Halo3, "levels\\multi\\riverworld\\riverworld") else { return };
        let sampling = level_sampling_load(&provider, &level, SamplingOptions::default());
        let mut inputs = object_lighting_inputs_load(&provider, &level);
        let near = |kind: &str, x: f32, y: f32| {
            level
                .objects
                .iter()
                .position(|o| {
                    let p = &level.scenario.placements[o.placement as usize];
                    p.definition.as_ref().is_some_and(|d| d.path.ends_with(kind)) && (p.position.x - x).abs() < 0.05 && (p.position.y - y).abs() < 0.05
                })
                .unwrap_or_else(|| panic!("riverworld's {kind} at ({x}, {y})"))
        };
        let warthog = near("warthog", 85.704, -153.858);
        let pad = level
            .objects
            .iter()
            .position(|o| {
                let p = &level.scenario.placements[o.placement as usize];
                p.kind == blam_sim::objects::object_placement::ObjectType::Scenery && (p.position.x - 85.704).abs() < 0.01 && (p.position.y + 153.858).abs() < 0.01
            })
            .expect("the warthog's spawn pad");
        assert!(pad > warthog, "scenery is created after the vehicles");
        let object = &level.objects[warthog];

        // Control: the structure alone (the old rule).
        let (old, old_source, _) = object_lighting_sampled(&level, &sampling, &inputs, object);
        assert_eq!(old_source, LightingSource::Ray);

        let tags = blam_tags::test_kits::game_kit_tags(GameId::Halo3).unwrap_or_default();
        let source = blam_sim::tag_files::test_kits::kit_source_at(&tags, GameId::Halo3);
        inputs.objects = Some(std::sync::Arc::new(ObjectCollision::build(&level, &source, GameId::Halo3)));
        let all = objects_lighting_sampled(&level, &sampling, &inputs);
        let pad_light = stored_object_probe(&level, &level.objects[pad]).expect("the pad's stored scenery probe");
        assert_eq!(all[pad].1, LightingSource::SceneryProbe);
        let (light, source, _) = all[warthog];
        println!("warthog: {source:?} {:?} (old {:?}); pad {:?}", light.sh.0.map(|c| c[0]), old.sh.0.map(|c| c[0]), pad_light.sh.0.map(|c| c[0]));
        assert_eq!(source, LightingSource::Ray);
        assert_eq!(light, pad_light, "the warthog takes the pad's lighting");
        assert!(light.luminance0() > 2.0 * old.luminance0(), "the pad is sunlit, the ground under it is not");

        // Control: the pad not lit yet fails the ray; the sky follows.
        let (unlit, unlit_source, _) = object_lighting_sampled_after(&level, &sampling, &inputs, object, &|_| None);
        assert_eq!(unlit_source, LightingSource::Sky, "a met object without lighting fails the ray");
        assert_ne!(unlit, light);
    }

    /// The lighting context samples a created object as the assembly does
    /// (the same rule over the same sampler); some sample is not the
    /// default (must disagree: the sampler read the level).
    #[test]
    fn the_lighting_context_samples_as_the_assembly_does() {
        use blam_sim::scenario::scenario_level_assembly::{AssemblyOptions, halo3_level_assembly_with};
        let Some((level, provider)) = kit_level(GameId::Halo3, "levels\\multi\\riverworld\\riverworld") else { return };
        let options = AssemblyOptions { decals: false, decorators: false, light_decorators: false, ..AssemblyOptions::default() };
        let assembly = halo3_level_assembly_with(&level, &provider, &options);
        let context = Halo3ObjectLightingContext::load(&level, &provider);
        let count = level.objects.len().min(40);
        let mut lit = 0;
        for (created, expected) in assembly.object_lights.iter().enumerate().take(count) {
            let sample = context.sample(&level, created as u32).expect("a created object");
            assert_eq!(sample, expected.light, "object {created}");
            lit += usize::from(sample != Sh9Light::default_sample());
        }
        println!("riverworld: {count} objects sampled, {lit} not the default");
        assert!(lit > 0, "some object takes a sample of the level");
        assert!(context.sample(&level, level.objects.len() as u32).is_none(), "no such object");
    }
}

/// MCC's object fade modifier on Halo 3 objects.
#[cfg(test)]
mod mcc_fade_tests {
    use super::*;
    
    
    
    
    use blam_sim::render::render_objects::*;
    use blam_sim::render::render_objects_reach::*;
    
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::RealPoint3d;

    /// The default video setting makes the tag's 1 a 3, and a warthog's
    /// 120/130 fade 360/390: whole at 200, half at 375, gone past 390, by
    /// the distance the camera's field of view scales. The
    /// control: the tag's fade alone (modifier 1) has it gone at 200. A
    /// model with no fade distances keeps the size rule whatever the
    /// modifier.
    #[test]
    fn mcc_triples_the_object_fade_distances() {
        assert_eq!(mcc_object_fade_modifier(1.0, 2), OBJECT_FADE_MODIFIER);
        assert_eq!((mcc_object_fade_modifier(1.0, 0), mcc_object_fade_modifier(1.0, 1), mcc_object_fade_modifier(4.0, 2)), (0.5, 1.0, 3.0));
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_2, speed: 1.0 };
        let view = camera.view([1280, 720]);
        let at = |d: f32| BoundingSphere { center: [d, 0.0, 0.0], radius: 1.0 };
        // A part of the object, whose own size and place do not count.
        let part = BoundingSphere { center: [0.0; 3], radius: 0.01 };
        let scale = blam_sim::decorators::decorator_draw::camera_fov_scale(&view);
        let warthog = |m: f32, lod: f32| FadeRange::of_object(mcc_object_fade(120.0, 130.0, m, &at(lod / scale))).alpha(&view, &part);
        assert_eq!(warthog(OBJECT_FADE_MODIFIER, 200.0), 1.0);
        assert!((warthog(OBJECT_FADE_MODIFIER, 375.0) - 0.5).abs() < 1e-3);
        assert_eq!(warthog(OBJECT_FADE_MODIFIER, 390.1), 0.0);
        assert_eq!(warthog(1.0, 200.0), 0.0, "control: the tag's fade alone");
        // 720 lines at 90° make a radius-1 sphere 720 / d pixels: 33, half
        // of 36 to 30, at 21.8.
        let by_size = |d: f32| FadeRange::of_object(mcc_object_fade(0.0, 0.0, OBJECT_FADE_MODIFIER, &at(d)));
        assert_eq!(by_size(10.0).distance, None);
        assert_eq!((by_size(10.0).alpha(&view, &part), by_size(40.0).alpha(&view, &part)), (1.0, 0.0));
        assert!((by_size(720.0 / 33.0).alpha(&view, &part) - 0.5).abs() < 0.02, "the root's pixels, not the part's");
        assert_eq!(object_fade_modifier(blam_tags::game::GameId::Halo3Odst), 1.0, "ODST: the tag's");
        assert_eq!(object_fade_modifier(blam_tags::game::GameId::Halo3), 3.0, "control: Halo 3 MCC's");
    }

    /// Reach: a model with neither distance set takes 100 × its radius (at
    /// least 25) and 0.8 of that, so a radius-1 crate disappears at 100 and
    /// with MCC's ×3 at 300, fading from 240. The controls: the Halo 3 rule
    /// on the same tag values (0/0) fades by size, not by distance; and the
    /// tag's 1 alone gone at 100.
    #[test]
    fn reach_objects_fade_by_their_postprocessed_model_distances() {
        // f32 products, as the game's (`1.2f · 50` is 60.000004).
        let near = |got: (f32, f32), want: (f32, f32)| assert!((got.0 - want.0).abs() < 1e-4 && (got.1 - want.1).abs() < 1e-4, "{got:?} against {want:?}");
        near(reach_model_lod_postprocess(0.0, 0.0, 1.0), (80.0, 100.0));
        near(reach_model_lod_postprocess(0.0, 0.0, 0.1), (20.0, 25.0));
        near(reach_model_lod_postprocess(0.0, 0.0, 0.0), (2.0, 2.5));
        near(reach_model_lod_postprocess(50.0, 0.0, 1.0), (50.0, 60.0));
        near(reach_model_lod_postprocess(0.0, 50.0, 1.0), (40.0, 50.0));
        near(reach_model_lod_postprocess(60.0, 50.0, 1.0), (60.0, 60.0));
        assert_eq!(reach_object_fade_modifier(1.0, 2), REACH_OBJECT_FADE_MODIFIER);
        assert_eq!(reach_object_fade_modifier(4.0, 2), 8.0, "Reach clamps to 8, not 3");
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: std::f32::consts::FRAC_PI_2, speed: 1.0 };
        let view = camera.view([1280, 720]);
        // The object at the eye's +x, radius 1: its LOD distance is
        // (x − 1)·s, s the collection's LOD of a 90° view, (π/2)/0.86.
        let s = blam_sim::visibility::visibility_collection::collection_lod_scale(&view);
        assert!((s - std::f32::consts::FRAC_PI_2 / 0.86).abs() < 1e-4);
        let sphere = |x: f32| BoundingSphere { center: [x, 0.0, 0.0], radius: 1.0 };
        let x_at = |lod: f32| 1.0 + lod / s;
        // The fade reads the object's sphere it was made with, not the one
        // handed to `alpha` (a part's): the probe sphere only places nothing.
        let probe = BoundingSphere { center: [0.0; 3], radius: 0.0 };
        let fade_at = |begin: f32, disappear: f32, m: f32, lod: f32| FadeRange::of_object(reach_object_fade(begin, disappear, m, &sphere(x_at(lod)))).alpha(&view, &probe);
        let (b, d) = reach_model_lod_postprocess(0.0, 0.0, 1.0);
        assert_eq!(fade_at(b, d, REACH_OBJECT_FADE_MODIFIER, 239.0), 1.0);
        assert!((fade_at(b, d, REACH_OBJECT_FADE_MODIFIER, 270.0) - 0.5).abs() < 1e-3);
        assert_eq!(fade_at(b, d, REACH_OBJECT_FADE_MODIFIER, 300.5), 0.0);
        // A cut where begin meets disappear.
        assert_eq!((fade_at(60.0, 60.0, 1.0, 59.9), fade_at(60.0, 60.0, 1.0, 60.1)), (1.0, 0.0));
        // Controls.
        assert_eq!(FadeRange::of_object(mcc_object_fade(0.0, 0.0, OBJECT_FADE_MODIFIER, &probe)).distance, None, "Halo 3's rule fades a 0/0 model by size");
        assert_eq!(fade_at(b, d, 1.0, 200.0), 0.0, "the tag's modifier alone");
        // The centre distance alone (no radius, no LOD scale) would keep the
        // object at x = 200 whole; the game's LOD distance, 199·s ≈ 363, is past 300.
        assert_eq!(FadeRange::of_object(reach_object_fade(b, d, REACH_OBJECT_FADE_MODIFIER, &sphere(200.0))).alpha(&view, &probe), 0.0, "control: the LOD distance");
    }
}


use blam_sim::objects::objects::object_attached_sphere;

use crate::render::render_visibility::ultimate_parents;

/// A scene object's attached sphere, which the game lists and locates it
/// by: [`object_attached_sphere`] of its bounding sphere
/// (`ObjectInstance::sphere`) and its descendants'.
pub fn attached_sphere(scene: &Scene, object: u32) -> Option<BoundingSphere> {
    let root = scene.objects.get(object as usize)?;
    let mut descendants = Vec::new();
    let mut pending: Vec<u32> = root.attachments.iter().map(|a| a.0).collect();
    // Bounded, in case attachments form a loop.
    let mut left = scene.objects.len();
    while let Some(child) = pending.pop() {
        let Some(child) = scene.objects.get(child as usize).filter(|_| left > 0) else { continue };
        left -= 1;
        descendants.push(child.sphere);
        pending.extend(child.attachments.iter().map(|a| a.0));
    }
    Some(object_attached_sphere(&root.sphere, descendants))
}

/// Where each of a scene's objects is located from: the ultimate parent
/// (a child is not connected to the map itself; it draws where its parent
/// is listed), that parent's [`attached_sphere`] and its position.
pub struct AttachedBounds {
    by_pick: HashMap<PickId, u32>,
    roots: Vec<u32>,
}

impl AttachedBounds {
    /// The bounds of `scene`'s objects.
    pub fn of(scene: &Scene) -> Self {
        let by_pick = scene.objects.iter().enumerate().map(|(i, o)| (o.pick, i as u32)).collect();
        AttachedBounds { by_pick, roots: ultimate_parents(scene) }
    }

    /// For the object `pick` names: its ultimate parent (a `scene.objects`
    /// index), that parent's attached sphere and its position.
    pub fn root_of(&self, scene: &Scene, pick: PickId) -> Option<(u32, BoundingSphere, [f32; 3])> {
        let object = *self.by_pick.get(&pick)?;
        let root = *self.roots.get(object as usize)?;
        let t = &scene.objects.get(root as usize)?.transform;
        Some((root, attached_sphere(scene, root)?, [t[9], t[10], t[11]]))
    }
}

#[cfg(test)]
mod object_location_tests {
    use blam_sim::structures::cluster_partitions::ObjectLocationRetry;
    use blam_sim::structures::cluster_partitions::engine_point;
    use crate::render::render_visibility::level_object_partition;
    use crate::render::render_visibility::partition_objects;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::LoadedLevel;
    use crate::main::main_game::load_level;
    use crate::render::render_objects::{AttachedBounds, attached_sphere};
    use blam_sim::objects::objects::OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE;
    use blam_tags::math::real_math::BoundingSphere;
    use blam_sim::visibility::visibility_collection::FadeRange;
    use crate::render::render_instance::PickId;
    use crate::render::render_objects::FunctionSlot;
    use crate::render::render_objects::ModelId;
    use crate::render::render_objects::ObjectId;
    use crate::render::render_objects::ObjectInstance;
    use crate::render::render_objects::ObjectLighting;
    use crate::render::render_objects::RegionMask;
    use crate::render::render_instance::DrawableTags;
    use crate::render::render_scene::Scene;
    use blam_tags::game::GameId;
    use blam_sim::physics::collisions::LeafLocator;
    use blam_sim::structures::cluster_partitions::structure_clusters_in_sphere;

    /// `machines[0]`, `[1]` and `[2]` (`avalanche_man_cannon_01`, the
    /// cannon's moving core inside its structure shell), each with the
    /// cluster the user's camera was in near it (shots 8 and 1).
    /// The buried cannons, each with the cluster of the user's camera that
    /// saw it (23 in shot 8, 6 in shot 1); machines[0], the −x mirror of
    /// machines[1], was in no shot, so only its listing is checked.
    const BURIED: [([f32; 3], Option<u16>); 3] = [
        ([-26.997_9, -4.298_59, -4.365_41], None),
        ([27.039_4, -4.287_32, -4.352_309], Some(23)),
        ([48.102_92, 33.639_68, -0.241_519_8], Some(6)),
    ];

    fn avalanche() -> Option<std::sync::Arc<LoadedLevel>> {
        let game = GameId::Halo3;
        let tags = blam_tags::test_kits::game_kit_tags(game)?;
        let file = tags.join("levels/multi/s3d_avalanche/s3d_avalanche.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return None;
        }
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\multi\\s3d_avalanche\\s3d_avalanche".to_owned(),
            document: None,
            selection: None,
        };
        Some(load_level(request).expect("s3d_avalanche loads"))
    }

    /// The object instances whose origin is `at`.
    fn instances_at(loaded: &LoadedLevel, at: [f32; 3]) -> Vec<u32> {
        let scene = &loaded.scene.scene;
        (0..scene.instances.len() as u32)
            .filter(|&i| {
                let instance = &scene.instances[i as usize];
                let t = &instance.transform;
                instance.tags.intersects(DrawableTags::OBJECT) && (0..3).all(|k| (t[9 + k] - at[k]).abs() < 1.0e-3)
            })
            .collect()
    }

    /// The cannons, whose sphere centres lie in the ground, are located and
    /// listed (in the cluster of the user's camera near them, where a shot
    /// saw them) once the partition first looks as
    /// `object_find_initial_location` does. Control: without that search
    /// (the reconnect's retry alone, the old rule) each is outside.
    #[test]
    fn avalanche_buried_man_cannons_join_the_clusters_around_them() {
        let Some(loaded) = avalanche() else { return };
        let level = &loaded.level;
        let partition = level_object_partition(level, &loaded.scene.scene);
        let old = partition_objects(
            &loaded.scene.scene,
            ObjectLocationRetry::for_game(level.scenario.game),
            None,
            &|p| level.collision.cluster_at(level.active, engine_point(p)),
            &|start, centre, radius, max| structure_clusters_in_sphere(&level.portals, start, engine_point(centre), radius, max),
        );
        let listed_in = |p: &blam_sim::structures::cluster_partitions::ObjectPartition, i: u32| {
            let mut clusters: Vec<u16> = p.clusters.iter().filter(|(_, l)| l.contains(&i)).map(|(k, _)| k.1).collect();
            clusters.sort_unstable();
            clusters
        };
        for (at, cluster) in BURIED {
            let instances = instances_at(&loaded, at);
            assert!(!instances.is_empty(), "a cannon at {at:?}");
            for i in instances {
                println!("cannon at {at:?}, instance {i}: located {:?}, listed in {:?}", partition.location.get(&i), listed_in(&partition, i));
                assert!(partition.location.contains_key(&i), "instance {i} is located");
                let listed = listed_in(&partition, i);
                assert!(!listed.is_empty(), "instance {i} is listed");
                if let Some(cluster) = cluster {
                    assert!(listed.contains(&cluster), "instance {i} is listed in cluster {cluster}");
                }
                assert_eq!(old.location.get(&i), None, "control: the retry alone leaves instance {i} outside");
                assert!(listed_in(&old, i).is_empty(), "control: instance {i} listed nowhere");
            }
        }
    }

    /// H2AMP ca_ascension (the user's report: no floating boulders, no ring
    /// surface below the level): `machines[0]`, the Halo ring sections
    /// (`ca_ascension_halosections`, placed at the origin), and
    /// `scenery[0]`, the floating rocks (`ca_ascension_spacepotatoes`, at
    /// (0, 0, 1.1027)), have their sphere centres in the void outside every
    /// cluster. `object_find_initial_location` (360 X 0x84A502F0, MCC
    /// `halo2a_tag_test` 0x140E41780) finds them from the structure their
    /// spheres touch, so each is located and listed in the cluster of the
    /// user's camera (`ca_ascension_bsp01` cluster 3). Control: the
    /// reconnect's retry alone (the old rule) leaves each outside.
    #[test]
    fn ca_ascension_ring_and_rocks_outside_the_structure_join_its_clusters() {
        let game = GameId::Halo2Amp;
        let Some(tags) = blam_tags::test_kits::game_kit_tags(game) else { return };
        let file = tags.join("levels/sway/ca_ascension/ca_ascension.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H2AEK", &file);
            return;
        }
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\sway\\ca_ascension\\ca_ascension".to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("ca_ascension loads");
        let level = &loaded.level;
        let partition = level_object_partition(level, &loaded.scene.scene);
        let old = partition_objects(
            &loaded.scene.scene,
            ObjectLocationRetry::for_game(level.scenario.game),
            None,
            &|p| level.collision.cluster_at(level.active, engine_point(p)),
            &|start, centre, radius, max| structure_clusters_in_sphere(&level.portals, start, engine_point(centre), radius, max),
        );
        let listed_in = |p: &blam_sim::structures::cluster_partitions::ObjectPartition, i: u32| {
            let mut clusters: Vec<u16> = p.clusters.iter().filter(|(_, l)| l.contains(&i)).map(|(k, _)| k.1).collect();
            clusters.sort_unstable();
            clusters
        };
        let index = crate::render::render_picking_placements::PlacementIndex::build(level, &loaded.scene);
        for (name, subject) in [("halosections", "machine[0]"), ("spacepotatoes", "scenery[0]")] {
            let subject = blam_sim::scenario::scenario_subjects::SubjectRef::parse(subject).expect("a subject");
            let definition = index.placement_of(&subject).and_then(|p| level.scenario.placements.get(p as usize)).and_then(|p| p.definition.as_ref()).map(|d| d.path.clone());
            assert!(definition.as_deref().is_some_and(|d| d.ends_with(name)), "{subject:?} is {name}: {definition:?}");
            let instances = index.instances_of(&subject).to_vec();
            assert!(!instances.is_empty(), "{name}'s instances");
            for i in instances {
                println!("{name} instance {i}: located {:?}, listed in {:?}", partition.location.get(&i), listed_in(&partition, i));
                assert!(partition.location.contains_key(&i), "{name} instance {i} is located");
                assert!(listed_in(&partition, i).contains(&3), "{name} instance {i} is listed in the camera's cluster 3");
                assert_eq!(old.location.get(&i), None, "control: the retry alone leaves {name} instance {i} outside");
                assert!(listed_in(&old, i).is_empty(), "control: {name} instance {i} listed nowhere");
            }
        }
    }

    /// Reach 45_aftship: the four small hall doors (device resource machines 0–3,
    /// `m45_hall_door_small01`) sit in the hull's doorways with their
    /// attached sphere's centre just outside the hull, in no cluster (a ray
    /// from machine 0's centre meets BSP 1's hull 0.0003 away and its
    /// floor 0.77 below, within the 1.555 radius). Reach's `object_new`
    /// (360 X 0x82B3F830) calls `object_find_initial_location` (X
    /// 0x82B660D0, MCC `reach_tag_test` 0x140D45E40), whose
    /// `object_placement_find_initial_location` (X 0x82BD9B18, M
    /// 0x140D32630) finds a door from the surface its sphere touches: each
    /// door the sphere test finds is located there and listed there, and
    /// machine 0 is one. Control: the reconnect's retry alone (the old
    /// rule, which Reach used) leaves every door outside.
    #[test]
    fn aftship_hall_doors_outside_the_hull_join_the_cluster_their_spheres_touch() {
        use blam_sim::objects::objects::sphere_contact_cluster;
        use blam_sim::scenario::scenario_subjects::SubjectRef;
        let game = GameId::HaloReach;
        let Some(tags) = blam_tags::test_kits::game_kit_tags(game) else { return };
        let file = tags.join("levels/multi/45_aftship/45_aftship.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &file);
            return;
        }
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\multi\\45_aftship\\45_aftship".to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("45_aftship loads");
        let level = &loaded.level;
        let scene = &loaded.scene.scene;
        let partition = level_object_partition(level, scene);
        let old = partition_objects(
            scene,
            ObjectLocationRetry::for_game(level.scenario.game),
            None,
            &|p| level.collision.cluster_at(level.active, engine_point(p)),
            &|start, centre, radius, max| structure_clusters_in_sphere(&level.portals, start, engine_point(centre), radius, max),
        );
        let listed = |p: &blam_sim::structures::cluster_partitions::ObjectPartition, at: blam_sim::structures::structure_bsp_constants::ClusterReference, i: u32| {
            p.clusters.get(&(at.bsp, at.cluster)).is_some_and(|l| l.contains(&i))
        };
        let bounds = AttachedBounds::of(scene);
        let index = crate::render::render_picking_placements::PlacementIndex::build(level, &loaded.scene);
        let mut found = Vec::new();
        // Merge ordinals depend on which resource layers were selected.
        // Identify the four rows by the actual tag that owns them.
        let owners: Vec<_> = level.scenario.merges.sources.iter().enumerate().filter_map(|(i, source)| {
            (source.group == "scenario_devices_resource"
                && source.path == r"levels\multi\45_aftship\resources\45_aftship").then_some(i)
        }).collect();
        let [owner] = owners[..] else { panic!("expected a unique Aftship device resource: {owners:?}") };
        for door in 0..4 {
            let subject = SubjectRef::parse(&format!("machine@{owner}[{door}]")).expect("a subject");
            let definition = index.placement_of(&subject).and_then(|p| level.scenario.placements.get(p as usize)).and_then(|p| p.definition.as_ref()).map(|d| d.path.clone());
            assert!(definition.as_deref().is_some_and(|d| d.ends_with("m45_hall_door_small01")), "{subject:?} is a hall door: {definition:?}");
            // The instances the partition takes (`partition_objects`).
            let instances: Vec<u32> = index
                .instances_of(&subject)
                .iter()
                .copied()
                .filter(|&i| {
                    let tags = scene.instances[i as usize].tags;
                    tags.intersects(DrawableTags::OBJECT) && !tags.intersects(DrawableTags::RIG.union(DrawableTags::SKY))
                })
                .collect();
            assert!(!instances.is_empty(), "door {door}'s object instances");
            for i in instances {
                let (_, sphere, _) = bounds.root_of(scene, scene.instances[i as usize].pick).expect("the door's attached sphere");
                // A door whose sphere centre is inside a cluster is located
                // there by the search's first step (the centre, 0x82B660D0);
                // the old Reach rule, which started from the origin, left it
                // outside.
                if let Some(inside) = level.collision.cluster_at(level.active, engine_point(sphere.center)) {
                    println!("door {door} instance {i}: centre inside {inside:?}, old rule {:?}", old.location.get(&i));
                    assert_eq!(partition.location.get(&i), Some(&inside), "door {door} instance {i} is located at its centre's cluster");
                    assert_eq!(old.location.get(&i), None, "control: the old rule left door {door} instance {i} outside");
                    continue;
                }
                assert_eq!(old.location.get(&i), None, "control: the retry alone leaves door {door} instance {i} outside");
                assert!(old.clusters.values().all(|l| !l.contains(&i)), "control: door {door} instance {i} listed nowhere");
                let touched = sphere_contact_cluster(&level.collision, level.active, sphere.center, sphere.radius);
                println!("door {door} instance {i}: sphere {sphere:?} touches {touched:?}, located {:?}", partition.location.get(&i));
                if let Some(at) = touched {
                    assert_eq!(partition.location.get(&i), Some(&at), "door {door} instance {i} is located where its sphere touches the hull");
                    assert!(listed(&partition, at, i), "door {door} instance {i} is listed in its location {at:?}");
                    found.push(door);
                }
            }
        }
        assert!(found.contains(&0), "machine 0's sphere touches the hull: doors found {found:?}");
    }

    fn object(at: [f32; 3], radius: f32, attachments: Vec<u32>, pick: u32) -> ObjectInstance {
        let mut transform = blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
        transform[9..12].copy_from_slice(&at);
        ObjectInstance {
            model: ModelId(0),
            transform,
            pose: None,
            regions: RegionMask::default(),
            change_colors: [[1.0; 3]; 4],
            functions: FunctionSlot(0),
            lighting: ObjectLighting::None,
            attachments: attachments.into_iter().map(ObjectId).collect(),
            pick: PickId::object(pick),
            sphere: BoundingSphere { center: at, radius },
            fade: FadeRange::default(),
        }
    }

    /// An object's attached sphere keeps its own centre and holds its
    /// children's and grandchildren's spheres, 0.1 wider; a child is located
    /// from its ultimate parent. Control: a lone object's is its own sphere
    /// 0.1 wider.
    #[test]
    fn attached_spheres_hold_the_children_about_the_parents_centre() {
        let scene = Scene {
            objects: vec![
                object([0.0; 3], 1.0, vec![1], 10),
                object([3.0, 0.0, 0.0], 0.5, vec![2], 11),
                object([0.0, 4.0, 0.0], 2.0, Vec::new(), 12),
                object([9.0, 9.0, 9.0], 0.25, Vec::new(), 13),
            ],
            ..Default::default()
        };
        let parent = attached_sphere(&scene, 0).expect("a sphere");
        assert_eq!(parent.center, [0.0; 3]);
        assert!((parent.radius - (6.0 + OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE)).abs() < 1e-5, "{parent:?}");
        let bounds = AttachedBounds::of(&scene);
        let (root, sphere, position) = bounds.root_of(&scene, PickId::object(12)).expect("the grandchild's root");
        assert_eq!((root, sphere.center, position), (0, [0.0; 3], [0.0; 3]));
        let lone = attached_sphere(&scene, 3).expect("a sphere");
        assert!((lone.radius - (0.25 + OBJECT_BOUNDING_SPHERE_MOTION_DISTANCE)).abs() < 1e-6, "control: {lone:?}");
        assert_eq!(bounds.root_of(&scene, PickId::object(13)).map(|r| r.0), Some(3));
    }
}
