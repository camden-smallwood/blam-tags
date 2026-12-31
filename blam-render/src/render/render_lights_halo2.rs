//! Halo 2 draws the camera's surfaces again for each admitted light (MCC Sapien `0x815DC0`).

use std::sync::Arc;

use blam_sim::render::render_layers_dx9::Dx9Layer;

use crate::render::views::render_view_frame::Out;
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{DrawOrder, PassFilter, Select, StageDesc, StageView, TargetRef, TargetSet};
use crate::render::render_visibility::VisibleSet;

/// Extern 9 at `0xD8E5E0`: linear min, mag and mip, with a black border
/// on all three axes. The distance attenuation volume has six mip levels.
pub fn falloff_sampler() -> SamplerState {
    SamplerState {
        address: [wgpu::AddressMode::ClampToBorder; 3],
        filter: Filter::Trilinear,
        anisotropy: 1,
        border: Some([0.0; 4]),
        lod: [None, Some(5)],
    }
}

use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::light_locations::LightListing;
use blam_sim::objects::lights_halo2::{H2GelRows, H2LightDefinition, H2LitLight, overbrighten};
use blam_sim::objects::object_placement::ObjectType;
use blam_sim::render::render_light_suppression_halo2::Halo2SuppressionCandidate;
use blam_sim::render::render_lightmap_shadows_halo2::{Halo2ShadowTaps, halo2_lamp_registers};
use blam_sim::render::render_lights_dx9::Dx9Light;
use blam_sim::render::render_view::{View, look_along, reversed_projection};
use blam_sim::render_methods::render_method_forms::BitmapUse;
use blam_sim::scenario::scenario_level_assembly::{LevelLight, LevelLightDefinition};
use blam_tags::math::real_math::{SphereTest, dot, length, scaled, sphere_test, unit_above};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo2Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_lightmap_shadows_dx9::{C2, LAMP_CASTER, LAMP_MAP, LAMP_MASK, LAMP_MASK_NEAR, VERTEX_REGISTERS, with_registers};
use crate::render::render_light_patterns::{LightImage, LightPattern, RerenderLight};
use crate::render::render_light_suppression_halo2::light_levels;
use crate::render::render_lights_screen::{LightVolume, light_bounds};
use crate::render::render_receivers::{ReceiverKinds, ReceiverQuery, draw_again_where};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{CasterMap, ShadowGenerate, map_key};
use crate::render::render_stages::{ClearValues, DrawOverrides, DrawStage, OverrideValue, Read, TargetDesc, TextureSlot};
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{Halo2Game, Halo2View, Halo2ViewState};
use crate::render::views::render_player_view_halo2::camera_alone_sees;
use crate::render_methods::dx9_material::layer_entry;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};

use blam_shade::interface::TextureKind;
use blam_tags_definitions::runtime::TagReference;

const LAMP_DEPTH: TargetRef = TargetRef::Frame(TargetId::LightShadowDepth);
/// The game's depth, 0 near and 1 far, as a color: `shadow_generate` writes it
/// and `shadow_apply_combined` compares it. Beside it is a depth buffer.
const LAMP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
/// Both are cleared to the far end (Sapien `0x822AC0`).
const LAMP_CLEAR: ClearValues = ClearValues { color: Some([1.0; 4]), depth: Some(1.0), stencil: None };

/// Extern 10 at `0xD8E5E0`: linear min, mag and mip, with a black border.
fn gel_sampler() -> SamplerState {
    SamplerState {
        address: [wgpu::AddressMode::ClampToBorder; 3],
        filter: Filter::Trilinear,
        anisotropy: 1,
        border: Some([0.0; 4]),
        lod: [None; 2],
    }
}

struct PlacedLight {
    placement: LevelLight,
    definition: Arc<LightDefinition>,
    listed: LightListing,
}

pub struct Halo2Lights {
    placed: Vec<PlacedLight>,
    images: Vec<(TagReference, usize, MaterialTexture)>,
    immediate: Vec<TagReference>,
    /// The lights whose `shadow tap bias` is not `3 tap`.
    taps: Vec<(TagReference, Halo2ShadowTaps)>,
    in_level: bool,
}

impl Halo2Lights {
    pub fn load(cx: &LoadCx<'_>, _sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let mut placed = Vec::new();
        if let Some(level) = cx.level {
            for light in &level.assembly.lights.lights {
                let LevelLightDefinition::Tag(tag) = &light.definition else { continue };
                let Some(listed) = LightListing::of_level(&level.level, &light.search) else { continue };
                match cx.tags.runtime::<LightDefinition>(tag, &()) {
                    Ok(definition) => placed.push(PlacedLight { placement: light.clone(), definition, listed }),
                    Err(error) => cx.note(error.to_string()),
                }
            }
        }
        let definitions = placed.iter().map(|row| &row.definition)
            .chain(cx.carried.lights.iter().map(|light| &light.definition))
            .chain(&cx.effects.runnable().lights);
        let build = cx.materials()?;
        let mut images = Vec::new();
        let mut immediate = Vec::new();
        let mut taps: Vec<(TagReference, Halo2ShadowTaps)> = Vec::new();
        for definition in definitions {
            let LightDefinition::Halo2(definition) = &**definition else { continue };
            if !immediate.contains(&definition.tag)
                && cx.tags.tag(&definition.tag).is_ok_and(|tag| tag.root().has_flag("flags", "light framerate killer"))
            {
                immediate.push(definition.tag.clone());
            }
            if !taps.iter().any(|(tag, _)| *tag == definition.tag)
                && let Ok(tag) = cx.tags.tag(&definition.tag)
            {
                let of_light = Halo2ShadowTaps::from_option(&tag.root().option("shadow tap bias"));
                if of_light != Halo2ShadowTaps::default() {
                    taps.push((definition.tag.clone(), of_light));
                }
            }
            let Some(image) = definition.gel.as_ref() else { continue };
            let index = image.image as usize;
            if images.iter().any(|(tag, at, _)| tag == &image.bitmap && *at == index) {
                continue;
            }
            if let Ok(key) = cx.tags.key(&image.bitmap)
                && let Some(texture) = build.textures.get(cx.tags, &BitmapUse::Tag(key), index as u32, TextureKind::D2, gel_sampler())
            {
                images.push((image.bitmap.clone(), index, texture));
            }
        }
        Ok(Some(Self { placed, images, immediate, taps, in_level: cx.level.is_some() }))
    }

    fn definition<'a>(&'a self, cx: &'a FrameContext<'_>, light: u32) -> Option<&'a H2LightDefinition> {
        let index = light as usize;
        let definition = if let Some(placed) = self.placed.get(index) {
            &placed.definition
        } else {
            let world = &cx.sim.effects.lights;
            world.definition(world.iter().nth(index - self.placed.len())?.key)?
        };
        match &**definition {
            LightDefinition::Halo2(definition) => Some(definition),
            _ => None,
        }
    }

    fn receives(&self, cx: &ViewContext<'_>, index: u32, lit: &H2LitLight, level: f32, shadow: bool) -> Option<RerenderLight> {
        let &H2LitLight { light, gel, size_sphere, .. } = lit;
        let volume = match gel {
            Some(_) => LightVolume::sphere(size_sphere.center, size_sphere.radius)?,
            None => {
                // The coarsest of the six mips is one texel per axis. Each
                // axis can extend by half of that texel past the 0..1 domain.
                LightVolume::sphere(light.position, light.radius)?.grown((2.0 * 3f32.sqrt() - 1.0) * light.radius)
            }
        };
        let bounds = light_bounds(&cx.input.view, &volume)?;
        let planes = gel.map(projector_planes);
        let query = ReceiverQuery {
            world: cx.world,
            visible: cx.visible,
            sphere: volume.bounds(),
            planes: planes.as_ref(),
            want: ReceiverKinds { structure: true, instances: true, objects: true, transparents: false },
        };
        let receivers = draw_again_where(&query, |_, instance, _| {
            instance.object.is_none_or(|object| !camera_alone_sees(cx.input, cx.world.objects, object))
        });
        if receivers.instances.is_empty() {
            return None;
        }
        let color = scaled(light.color, level);
        let specular = if lit.no_specular { [0.0; 3] } else { scaled(light.specular, level) };
        let mut constants = [[0.0; 4]; 5];
        if let Some(gel) = gel {
            constants[..4].copy_from_slice(&gel.rows);
            // U and V have no offsets. Keep the specular color in those two
            // slots and the sphere-only falloff slot until making the draw.
            constants[0][3] = specular[0];
            constants[1][3] = specular[1];
        }
        let [x, y, z] = light.position;
        constants[4] = [x, y, z, if gel.is_some() { specular[2] } else { light.falloff_scale() }];
        let pattern = gel.zip(lit.gel_image.as_ref()).and_then(|(gel, image)| {
            let (_, _, texture) = self.images.iter().find(|(tag, at, _)| *tag == image.bitmap && *at == image.image as usize)?;
            let [u, v, along, _] = gel.rows;
            Some(Arc::new(LightPattern { image: LightImage::Flat(texture.clone()), rows: [u, v, along], scroll: [0.0; 2] }))
        });
        Some(RerenderLight {
            light: index, color, volume, scissor: bounds.scissor, receivers: Arc::new(receivers), pattern,
            shadow: (shadow && gel.is_some()).then_some(0), constants,
        })
    }
}

fn projector_camera(gel: H2GelRows, side: u32, near_floor: f32) -> Option<View> {
    let [u, v, along, near] = gel.rows;
    let axis = [along[0], along[1], along[2]];
    let scale = length(axis);
    let forward = unit_above(scaled(axis, -1.0), 1e-6)?;
    let vertical = std::array::from_fn(|axis| along[axis] - 2.0 * v[axis]);
    let up = unit_above(vertical, 1e-6)?;
    let height = scale / length(vertical);
    let width = scale / length(std::array::from_fn(|axis| along[axis] - 2.0 * u[axis]));
    let front = ((0.5 - near[3]) / length([near[0], near[1], near[2]])).max(near_floor);
    let back = (1.0 - along[3]) / scale;
    if !height.is_finite() || !width.is_finite() || front >= back {
        return None;
    }
    Some(View {
        position: gel.apex, forward, size: [side; 2],
        view: look_along(gel.apex, forward, up),
        projection: reversed_projection(2.0 * height.atan(), width / height, front, Some(back)),
        ..View::default()
    })
}

fn projector_planes(gel: H2GelRows) -> [[f32; 4]; 6] {
    let [u, v, along, near] = gel.rows;
    let plane = |row: [f32; 4], limit: f32| {
        let [x, y, z, offset] = row;
        let normal = [-x, -y, -z];
        let norm = length(normal).max(f32::MIN_POSITIVE);
        [normal[0] / norm, normal[1] / norm, normal[2] / norm, (dot(normal, gel.apex) + limit - offset) / norm]
    };
    let opposite_side = |row: [f32; 4]| std::array::from_fn(|axis| row[axis] - if axis == 3 { 0.0 } else { along[axis] });
    [
        plane(u.map(|value| -value), 0.0),
        plane(opposite_side(u), 0.0),
        plane(v.map(|value| -value), 0.0),
        plane(opposite_side(v), 0.0),
        plane(near.map(|value| -value), 0.0),
        plane(along, 1.0),
    ]
}

/// `found`, each with the walk's place of the cluster that listed it and its own
/// number, in the order of the visibility collection: cluster by cluster as the walk reached them, and of each cluster the light
/// that was connected last first (0x671700, 0x673F70). The game stops at 128
/// (0x8136B0); ours draws them all.
fn collected<T>(mut found: Vec<(usize, u32, T)>) -> impl Iterator<Item = (u32, T)> {
    found.sort_by_key(|&(at, index, _)| (at, std::cmp::Reverse(index)));
    found.into_iter().map(|(_, index, light)| (index, light))
}

impl FrameFeature<Halo2Game> for Halo2Lights {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo2ViewState, out: &mut Halo2View) {
        let eye = cx.input.view.position;
        let planes = cx.input.view.frustum();
        let world = &cx.sim.effects.lights;
        let mut found = Vec::new();
        // The first cluster of the walk that lists it and sees it.
        let listed = |listing: Option<&LightListing>| {
            if !self.in_level {
                return Some(0);
            }
            listing.and_then(|listing| {
                cx.visible.and_then(|visible| visible.walk.as_deref()).map_or(Some(0), |walk| {
                    use blam_sim::structures::cluster_partitions::engine_point;
                    use blam_sim::visibility::visibility_projections_and_volumes::{SphereTest, visibility_volume_test_sphere};
                    let center = engine_point(listing.bounds.center);
                    walk.region.clusters.iter().position(|cluster| {
                        listing.clusters.contains(&cluster.cluster)
                            && walk.region.cluster_volumes(cluster).iter().any(|volume| {
                                visibility_volume_test_sphere(volume, center, listing.bounds.radius) != SphereTest::Outside
                            })
                    })
                })
            })
        };
        let mut add = |at, key, index, lit: H2LitLight, definition: &H2LightDefinition, parent, weapon, shadow| {
            let fade = definition.fade(&lit, eye);
            if fade > 0.0001 && sphere_test(&planes, &lit.size_sphere) != SphereTest::Outside {
                let size = cx.input.view.sphere_pixels(&lit.size_sphere);
                let candidate = Halo2SuppressionCandidate {
                    key, alpha: fade, size, parent, on_weapon: weapon,
                    framerate_killer: self.immediate.contains(&definition.tag),
                };
                let shadow = if shadow { definition.shadow_strength(&lit, eye) } else { 0.0 };
                found.push((at, index, (lit, shadow, candidate)));
            }
        };
        for (index, row) in self.placed.iter().enumerate() {
            let LightDefinition::Halo2(definition) = &*row.definition else { continue };
            if row.placement.cinematic_only || definition.first_person_only {
                continue;
            }
            let Some(at) = listed(Some(&row.listed)) else { continue };
            if let Some(lit) = definition.lit_in_level(&row.placement, cx.time) {
                add(at, u64::MAX - index as u64, index as u32, lit, definition, None, false, row.placement.casts_shadow && !definition.no_shadow);
            }
        }
        for (index, row) in world.iter().enumerate() {
            let Some(LitLight::Halo2(lit)) = &row.lit else { continue };
            let Some(LightDefinition::Halo2(definition)) = world.definition(row.key).map(Arc::as_ref) else { continue };
            if row.policy.first_person_only {
                continue;
            }
            let Some(at) = listed(row.listing.as_ref()) else { continue };
            let objects = cx.world.objects.objects();
            let owner = row.object.and_then(|object| objects.get(object));
            let root = owner.and_then(|owner| Some((owner.root, objects.get(owner.root)?)));
            if cx.input.only.is_none() && root.is_some_and(|(at, root)| Out::of(cx.input).leaves_out(root.kind, at)) {
                continue;
            }
            let parent = owner.filter(|_| !row.made_by_effect).map(|owner| owner.root.0);
            let weapon = owner.is_some_and(|owner| owner.kind == ObjectType::Weapon);
            let key = u64::from(row.key.run) << 32 | u64::from(row.key.slot);
            add(at, key, (index + self.placed.len()) as u32, lit.clone(), definition, parent, weapon, !row.policy.no_shadow);
        }
        let (lights, candidates): (Vec<_>, Vec<_>) =
            collected(found).map(|(index, (lit, shadow, candidate))| ((index, lit, shadow), candidate)).unzip();
        let levels = light_levels(&mut state.light.suppression, &candidates, cx.time, cx.dt);
        let mut by_light = vec![0.0; self.placed.len() + world.iter().count()];
        let mut maps = 0;
        let rerender = lights.into_iter().zip(levels).filter_map(|((index, lit, shadow), level)| {
            by_light[index as usize] = level;
            if level <= 0.0 {
                return None;
            }
            let mut redraw = self.receives(cx, index, &lit, level, shadow > 0.0)?;
            if redraw.shadow.is_some() {
                redraw.shadow = Some(maps);
                maps += 1;
            }
            Some(redraw)
        }).collect::<Vec<_>>();
        out.lights.levels = by_light.into();
        out.lights.rerender = rerender.into();
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for (_, _, texture) in &self.images {
            visit(texture.clone(), TextureKind::D2);
        }
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        // A warm frame (all clusters) asks for a lamp's shadow too.
        if (cx.input.all_clusters || cx.game.halo2().is_some_and(|view| view.lights.rerender.iter().any(|light| light.shadow.is_some())))
            && let Some(lamp) = ShadowRules::HALO2.lamp
        {
            out.push(TargetDesc::sized(TargetId::LightShadowMap, LAMP_FORMAT, [lamp.side; 2]));
            out.push(TargetDesc::sized(TargetId::LightShadowDepth, wgpu::TextureFormat::Depth32Float, [lamp.side; 2]));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        let Some(view) = cx.game.halo2() else { return };
        for light in view.lights.rerender.iter() {
            let Some(definition) = self.definition(cx, light.light) else { continue };
            let mut constants = light.constants;
            let [x, y, z, falloff] = constants[4];
            let frustum = constants[2][..3] != [0.0; 3];
            let specular = if frustum { [constants[0][3], constants[1][3], falloff] } else { [0.0; 3] };
            let with_specular = specular.iter().any(|&v| v > 0.01);
            let (colors, draws) = overbrighten(&Dx9Light { position: [x, y, z], color: light.color, specular, radius: 1.0 });
            constants[0][3] = 0.0;
            constants[1][3] = 0.0;
            let rows = [constants[0], constants[1], constants[2], constants[3]];
            let lamp = ShadowRules::HALO2.lamp;
            let gel = H2GelRows { apex: [x, y, z], rows };
            let taps = self.taps.iter().find(|(tag, _)| *tag == definition.tag).map(|(_, taps)| *taps).unwrap_or_default();
            // A gel light's volume is the sphere the game measures from.
            let near = taps.is_near(&light.volume.bounds(), cx.input.view.position);
            // Every kind of mask reads its gel by these.
            let registers = lamp.filter(|_| frustum).and_then(|lamp| halo2_lamp_registers(&gel, lamp.near, taps.spread(near), lamp.side));
            let map = light.shadow.and(registers).zip(lamp).and_then(|(registers, lamp)| Some((projector_camera(gel, lamp.side, lamp.near)?, registers)));
            let row = |[r, g, b]: [f32; 3]| OverrideValue::Vec4([r, g, b, 0.0]);
            let mut overrides = DrawOverrides::default();
            overrides.values.extend([
                (None, "u_light_position", row([x, y, z])),
                (None, "u_light_falloff", row([if frustum { 0.5 } else { falloff }, 0.0, 0.0])),
                (None, "u_gel_rows", OverrideValue::Rows(Arc::from(rows))),
                (None, "light_diffuse_color", row(colors.color)),
                (None, "light_specular_color", row(colors.specular)),
            ]);
            if let Some(registers) = registers {
                overrides.values.push((None, VERTEX_REGISTERS, OverrideValue::Rows(registers.into())));
            }
            if let Some(LightPattern { image: LightImage::Flat(texture), .. }) = light.pattern.as_deref() {
                overrides.textures.push((None, TextureSlot::Role(ExternTexture::AnalyticGobo), texture.clone()));
            }
            let index = light.light as usize;
            let running = index.checked_sub(self.placed.len()).and_then(|index| cx.sim.effects.lights.iter().nth(index));
            let owner = running.filter(|light| !light.made_by_effect).and_then(|light| light.object);
            let objects = cx.world.objects.objects();
            let parent = |object| {
                owner.is_some_and(|owner| {
                    object == owner
                        || std::iter::successors(objects.get(owner).and_then(|row| row.parent), |&parent| objects.get(parent)?.parent)
                            .take(16).any(|ancestor| ancestor == object)
                })
            };
            // Either flag counts only together with `ignore all parents` (Sapien
            // `0x814DC0`): the first keeps the light off its objects, the
            // second keeps them from casting. They still receive the shadow.
            let unlit_parents = definition.unlit_parents();
            let shadowless_parents = definition.shadowless_parents();
            let mut has_map = false;
            if let Some((map, registers)) = map {
                let planes = map.frustum();
                let mut casters = Vec::new();
                for &(slot, _) in &cx.visible.set.instances {
                    let row = cx.world.instance(slot);
                    let can_cast = match row.object {
                        Some(object) => {
                            definition.objects_cast && !(shadowless_parents && parent(object)) && !camera_alone_sees(cx.input, cx.world.objects, object)
                                && objects.definition_of(object).is_some_and(|definition| !definition.shadow.does_not_cast)
                        }
                        None => definition.environment_casts && row.tags.intersects(DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE)),
                    };
                    if can_cast && sphere_test(&planes, &cx.world.sphere(slot)) != SphereTest::Outside {
                        casters.push(slot);
                    }
                }
                if !casters.is_empty() {
                    let generate = ShadowGenerate {
                        entry: LAMP_CASTER, state: None, clear: LAMP_CLEAR,
                    };
                    let caster_map = CasterMap {
                        id: StageId::LightShadowMap, map: TargetId::LightShadowMap, format: LAMP_FORMAT,
                        generate: &generate, view: map, side: map.size[0], casters: &casters,
                    };
                    let key = map_key(cx.world, &map, map.size[0], (StageId::LightShadowMap, light.light), &casters);
                    let mut stage = with_registers(caster_map.stage(cx, key), registers);
                    stage.targets.depth = Some(LAMP_DEPTH);
                    out.push(Halo2Slot::LightReceivers, stage);
                    let placed = self.placed.get(index).and_then(|row| definition.lit_in_level(&row.placement, f64::from(cx.time)));
                    let lit = running.and_then(|light| match &light.lit {
                        Some(LitLight::Halo2(light)) => Some(light),
                        _ => None,
                    }).or(placed.as_ref());
                    let fade = lit.map_or(0.0, |lit| definition.shadow_strength(lit, cx.input.view.position));
                    // `$shadow_fade`: what `0x9F94D0` leaves of the light's shadow
                    // at the eye (Sapien, extern 16 at `0xAB0950`). The game puts 1
                    // for a light over several clusters with `force cast environment
                    // shadows through portals` (`0x814DC0`), which is not done here:
                    // the kit sets that flag on spheres alone, and those cast nothing.
                    overrides.values.push((None, C2, OverrideValue::Vec4([0.0, 0.0, 0.0, fade])));
                    has_map = true;
                }
            }
            let overrides = Arc::new(overrides);
            let parts = light.receivers.instances.iter().filter_map(|&(slot, _)| {
                Some((slot, Arc::clone(cx.visible.set.parts_of(slot)?)))
            }).collect();
            let mut visible = VisibleSet::new(light.receivers.instances.clone(), parts);
            if unlit_parents {
                visible.instances.retain(|&(slot, _)| cx.world.instance(slot).object.is_none_or(|object| !parent(object)));
            }
            let own = Arc::new(StageView { view: cx.input.view, visible: Some(visible), viewport: None });
            let mut push = |id, layer, color| out.push(Halo2Slot::LightReceivers, StageDesc {
                view: Some(Arc::clone(&own)),
                scissor: Some(light.scissor),
                depth_read_only: true,
                reads: match layer {
                    Dx9Layer::ShadowMask => vec![(LAMP_MAP, Read::Sample)],
                    Dx9Layer::LightAlbedo | Dx9Layer::GelMask => Vec::new(),
                    _ => vec![(TargetRef::Frame(TargetId::TexAccum), Read::Material)],
                },
                targets: TargetSet { color: vec![color], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                ..StageDesc::draw(id, DrawStage {
                    entry: match layer {
                        Dx9Layer::ShadowMask if near => LAMP_MASK_NEAR,
                        Dx9Layer::ShadowMask => LAMP_MASK,
                        _ => layer_entry(layer),
                    },
                    select: Select { tags: DrawableTags::ALL, pass: PassFilter::Opaque },
                    parts: Some(Arc::clone(&light.receivers.parts)),
                    overrides: Some(Arc::clone(&overrides)),
                    order: DrawOrder::BackToFront,
                    ..DrawStage::default()
                })
            });
            push(StageId::LightAlbedo, Dx9Layer::LightAlbedo, TargetRef::Frame(TargetId::TexAccum));
            if with_specular || has_map {
                // Gel and shadow, or the gel alone (Sapien `0x814860`).
                push(StageId::LightReceivers, if has_map { Dx9Layer::ShadowMask } else { Dx9Layer::GelMask }, TargetRef::Ldr);
                for _ in 0..draws {
                    push(StageId::LightDiffuse, Dx9Layer::LightFrustum, TargetRef::Ldr);
                    if with_specular {
                        push(StageId::LightSpecular, Dx9Layer::LightSpecular, TargetRef::Ldr);
                    }
                }
            } else {
                let layer = if frustum { Dx9Layer::LightGel } else { definition.diffuse_layer };
                for _ in 0..draws {
                    push(StageId::LightDiffuse, layer, TargetRef::Ldr);
                }
            }
        }
    }

    /// Every pass a lamp can add, over everything the level shows: the opening
    /// camera may see no lamp, and the first to come into view would wait for
    /// its pipelines. The lamp's shadow map takes every instance that can cast.
    fn warm_stages(&self, _cx: &FrameContext<'_>, out: &mut StageList<Halo2Game>) {
        if ShadowRules::HALO2.lamp.is_some() {
            out.push(Halo2Slot::LightReceivers, StageDesc {
                targets: TargetSet { color: vec![LAMP_MAP], depth: Some(LAMP_DEPTH), inputs: Vec::new() },
                clear: Some(LAMP_CLEAR),
                ..StageDesc::draw(StageId::LightShadowMap, DrawStage {
                    entry: LAMP_CASTER,
                    select: Select { tags: DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT), pass: PassFilter::All },
                    ..DrawStage::default()
                })
            });
        }
        let mut layers: Vec<(StageId, Dx9Layer, EntryName)> = [
            (StageId::LightAlbedo, Dx9Layer::LightAlbedo),
            (StageId::LightReceivers, Dx9Layer::GelMask),
            (StageId::LightDiffuse, Dx9Layer::LightFrustum),
            (StageId::LightSpecular, Dx9Layer::LightSpecular),
            (StageId::LightDiffuse, Dx9Layer::LightGel),
            (StageId::LightDiffuse, Dx9Layer::LightDiffuse),
            (StageId::LightDiffuse, Dx9Layer::LightDiffuseHigh),
            (StageId::LightDiffuse, Dx9Layer::LightDiffuseLow),
            (StageId::LightDiffuse, Dx9Layer::LightDiffuseVeryLow),
        ].into_iter().map(|(id, layer)| (id, layer, layer_entry(layer))).collect();
        if ShadowRules::HALO2.lamp.is_some() {
            layers.extend([LAMP_MASK, LAMP_MASK_NEAR].map(|entry| (StageId::LightReceivers, Dx9Layer::ShadowMask, entry)));
        }
        for (id, layer, entry) in layers {
            let color = if layer == Dx9Layer::LightAlbedo { TargetRef::Frame(TargetId::TexAccum) } else { TargetRef::Ldr };
            out.push(Halo2Slot::LightReceivers, StageDesc {
                depth_read_only: true,
                reads: match layer {
                    Dx9Layer::ShadowMask => vec![(LAMP_MAP, Read::Sample)],
                    Dx9Layer::LightAlbedo | Dx9Layer::GelMask => Vec::new(),
                    _ => vec![(TargetRef::Frame(TargetId::TexAccum), Read::Material)],
                },
                targets: TargetSet { color: vec![color], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                ..StageDesc::draw(id, DrawStage {
                    entry,
                    select: Select { tags: DrawableTags::ALL, pass: PassFilter::Opaque },
                    order: DrawOrder::BackToFront,
                    ..DrawStage::default()
                })
            });
        }
    }
}

impl LayerOutput for Halo2Lights {
    fn rebase(&mut self, _at: SceneBase) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cluster by cluster, in each the light connected last first; none is left
    /// out for its number.
    #[test]
    fn a_view_collects_its_lights_cluster_by_cluster() {
        let near = (0..100).map(|index| (0, index, ()));
        let far = (100..140).map(|index| (1, index, ()));
        let drawn: Vec<u32> = collected(far.chain(near).collect()).map(|(index, ())| index).collect();
        assert_eq!(drawn.len(), 140);
        assert_eq!(drawn[..2], [99, 98], "the last connected of the first cluster");
        assert_eq!(drawn[99..101], [0, 139]);
        assert_eq!(drawn[139], 100);
    }

    #[test]
    fn h2_falloff_volume_uses_all_six_mips_and_a_black_border() {
        let sampler = falloff_sampler();
        assert_eq!(sampler.address, [wgpu::AddressMode::ClampToBorder; 3]);
        assert_eq!(sampler.border, Some([0.0; 4]));
        assert_eq!(sampler.filter, Filter::Trilinear);
        assert_eq!(sampler.lod, [None, Some(5)]);
    }

    #[test]
    fn projector_receivers_are_inside_its_actual_shape() {
        use blam_sim::objects::lights_halo2::H2Frustum;
        use blam_tags::math::real_math::BoundingSphere;
        let form = H2Frustum { near_width: 1.0, stretch: 0.5, half_view: 0.5, falloff: 2.0, cutoff: 5.0, gel: None };
        let gel = form.rows([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).expect("valid frustum");
        let planes = projector_planes(gel);
        let test = |center| sphere_test(&planes, &BoundingSphere { center, radius: 0.01 });
        assert_ne!(test([2.0, 0.0, 0.0]), SphereTest::Outside);
        assert_eq!(test([-1.0, 0.0, 0.0]), SphereTest::Outside);
        assert_eq!(test([6.0, 0.0, 0.0]), SphereTest::Outside);
        assert_eq!(test([2.0, 0.0, 2.0]), SphereTest::Outside);
        let map = projector_camera(gel, 1024, 0.001).expect("map camera");
        assert_eq!(map.size, [1024; 2]);
        assert_eq!(map.position, gel.apex);
        assert_eq!(map.forward, [1.0, 0.0, 0.0]);
    }

    /// The lights a view admits draw their receivers again in
    /// `LightReceivers` (MCC Sapien `0x815DC0`), after self-illumination and
    /// before the transparents, where the hologram groups draw
    /// (`transparent_stages`, `0x81D5DB`).
    #[test]
    fn object_lights_draw_before_the_hologram_layer() {
        assert!(Halo2Slot::SelfIllumination < Halo2Slot::LightReceivers);
        assert!(Halo2Slot::LightReceivers < Halo2Slot::Transparents);
        assert_eq!(
            crate::render::views::render_player_view_halo2::entries::layer(Dx9Layer::Hologram, None),
            Some(crate::render::views::render_player_view_halo2::entries::HOLOGRAM),
            "the hologram layer has an entry of the frame's own, drawn with the transparents",
        );
    }

    /// Lockout's light volume is placed `dynamic only`: from the light's own
    /// place, looking about, a view draws its albedo then its diffuse right
    /// after self-illumination and before the transparents, and the light
    /// changes the picture. The control: its stages with no instance change
    /// nothing.
    mod kit {
        use std::sync::Arc;

        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::game::game_rules::GameRules;
        use blam_sim::scenario::scenario_level_assembly::LevelLightDefinition;
        use blam_sim::structures::cluster_partitions::engine_point;
        use blam_tags::game::GameId;

        use crate::harness::gates::compare;
        use crate::harness::world_shot::WorldShot;
        use crate::render::render_frame_ids::StageId;
        use crate::render::render_stages::StageView;
        use crate::render::render_visibility::VisibleSet;

        const SIZE: [u32; 2] = [640, 360];
        const LSB: f32 = 1.0 / 255.0;
        const LIGHT: [StageId; 5] = [StageId::LightAlbedo, StageId::LightDiffuse, StageId::LightSpecular, StageId::LightReceivers, StageId::LightShadowMap];

        #[test]
        fn lockout_draws_its_dynamic_lights() {
            let game = GameId::Halo2;
            let scenario = r"scenarios\multi\lockout\lockout";
            let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
            let level = shot.preview.level.clone().expect("a level");
            let placed: Vec<[f32; 3]> = level.assembly.lights.lights.iter()
                .filter(|light| matches!(light.definition, LevelLightDefinition::Tag(_)) && light.cluster.is_some() && !light.cinematic_only)
                .map(|light| light.position)
                .collect();
            assert!(!placed.is_empty(), "{scenario}: no dynamic light is placed");
            let mut chosen = None;
            'lights: for position in placed {
                for step in 0..4 {
                    let camera = FlyingCamera { position: engine_point(position), yaw: step as f32 * std::f32::consts::FRAC_PI_2, pitch: -0.5, ..FlyingCamera::default() };
                    let input = shot.input(camera.view(GameRules::of(Some(game)).camera, SIZE));
                    if shot.frame(&input).stages.stages.iter().any(|stage| stage.id == StageId::LightDiffuse) {
                        chosen = Some(input);
                        break 'lights;
                    }
                }
            }
            let input = chosen.unwrap_or_else(|| panic!("{scenario}: no view from a light's own place draws it"));
            let with = shot.draw(&input);
            assert!(with.stats.pipelines_failed == 0 && with.stats.errors.is_empty(), "{scenario}: {:?}", with.stats.errors);
            let ids: Vec<StageId> = with.frame.stages.stages.iter().map(|stage| stage.id).collect();
            // A light's own passes are cut to its scissor; the solid layers'
            // `LightAlbedo` into the texaccum target, with the texaccum pass
            // before the lightmap, is not one of them.
            let of_light: Vec<bool> = with.frame.stages.stages.iter().map(|stage| LIGHT.contains(&stage.id) && stage.scissor.is_some()).collect();
            let light_at = |id: StageId| (0..ids.len()).find(|&at| of_light[at] && ids[at] == id);
            let at = |id: StageId| ids.iter().position(|known| *known == id);
            let self_illumination = ids.iter().rposition(|id| *id == StageId::SelfIllumination).expect("self-illumination");
            let (albedo, diffuse) = (light_at(StageId::LightAlbedo).expect("the light's albedo"), light_at(StageId::LightDiffuse).expect("the light's diffuse"));
            let last = (0..ids.len()).rposition(|at| of_light[at]).expect("a light stage");
            assert!(self_illumination < albedo && albedo < diffuse, "{scenario}: {ids:?}");
            assert!(at(StageId::Transparents).is_none_or(|transparents| last < transparents), "{scenario}: the lights come before the transparents: {ids:?}");

            let without = shot.draw_changed(&input, |frame| frame.stages.stages.retain(|stage| !(LIGHT.contains(&stage.id) && stage.scissor.is_some())));
            let changed = compare(&with.ldr, &without.ldr, LSB).differing;
            assert!(changed > 0, "{scenario}: the light changed nothing");
            let emptied = shot.draw_changed(&input, |frame| {
                for stage in frame.stages.stages.iter_mut().filter(|stage| LIGHT.contains(&stage.id) && stage.scissor.is_some()) {
                    if let Some(own) = stage.view.as_mut() {
                        *own = Arc::new(StageView { view: own.view, visible: Some(VisibleSet::default()), viewport: own.viewport });
                    }
                }
            });
            assert_eq!(compare(&emptied.ldr, &without.ldr, LSB).differing, 0, "{scenario}: an empty light stage changed the picture");
        }

        /// A gel light that masks (one with specular, or with a shadow map)
        /// draws one mask before its frustum layer, with its shadow where it
        /// has one; each of its draws is the frustum layer, then the specular
        /// layer when it has one. The frustum layer reads what the
        /// mask leaves in the frame's alpha (`shadow_apply_combined`'s third
        /// implementation). All of a light's passes come after
        /// self-illumination and before the transparents, where the hologram
        /// layer draws. Foundation places `foun_frustum_white`, a projective
        /// light with a gel, specular and shadows, `dynamic only`. (midship's
        /// lights are all `lightmaps only` without a flare: Sapien makes none
        /// of them, `0x9F6E20`.)
        #[test]
        fn gel_lights_mask_then_light_before_the_hologram() {
            use blam_sim::render::render_layers_dx9::Dx9Layer;

            use crate::render::render_lightmap_shadows_dx9::{LAMP_MASK, LAMP_MASK_NEAR};
            use crate::render::render_stages::StageKind;
            use crate::render_methods::dx9_material::layer_entry;
            use crate::render_methods::render_method_submit::EntryName;

            let game = GameId::Halo2;
            let scenario = r"scenarios\multi\marathon\foundation\foundation";
            let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
            let level = shot.preview.level.clone().expect("a level");
            let placed: Vec<[f32; 3]> = level.assembly.lights.lights.iter()
                .filter(|light| matches!(light.definition, LevelLightDefinition::Tag(_)) && light.cluster.is_some() && !light.cinematic_only)
                .map(|light| light.position)
                .collect();
            assert!(!placed.is_empty(), "{scenario}: no dynamic light is placed");
            let (mask, frustum, specular) = (layer_entry(Dx9Layer::GelMask), layer_entry(Dx9Layer::LightFrustum), layer_entry(Dx9Layer::LightSpecular));
            let entries = |frame: &crate::render::views::render_view_frame::ViewFrame| -> Vec<(StageId, Option<EntryName>)> {
                frame.stages.stages.iter().map(|stage| (stage.id, match &stage.kind {
                    StageKind::Draw(draw) => Some(draw.entry),
                    _ => None,
                })).collect()
            };
            let masks = |entry: Option<EntryName>| [mask, LAMP_MASK, LAMP_MASK_NEAR].into_iter().any(|known| entry == Some(known));
            let mut found = None;
            'lights: for position in placed {
                for step in 0..4 {
                    let camera = FlyingCamera { position: engine_point(position), yaw: step as f32 * std::f32::consts::FRAC_PI_2, pitch: -0.5, ..FlyingCamera::default() };
                    let input = shot.input(camera.view(GameRules::of(Some(game)).camera, SIZE));
                    let frame = shot.frame(&input);
                    let stages = entries(&frame);
                    if stages.iter().any(|(_, entry)| masks(*entry)) {
                        // A light's own passes are cut to its scissor.
                        let of_light: Vec<bool> = frame.stages.stages.iter().map(|stage| LIGHT.contains(&stage.id) && stage.scissor.is_some()).collect();
                        found = Some((stages, of_light));
                        break 'lights;
                    }
                }
            }
            let (stages, of_light) = found.unwrap_or_else(|| panic!("{scenario}: no view from a light's own place draws a gel light's mask"));
            let ids: Vec<StageId> = stages.iter().map(|(id, _)| *id).collect();
            for (at, _) in stages.iter().enumerate().filter(|(_, (_, entry))| masks(*entry)) {
                assert_eq!(stages[at].0, StageId::LightReceivers, "{scenario}: {ids:?}");
                let mut next = at + 1;
                assert_eq!(stages[next], (StageId::LightDiffuse, Some(frustum)), "{scenario}: the mask comes right before the frustum layer: {ids:?}");
                while stages.get(next).is_some_and(|(_, entry)| *entry == Some(frustum)) {
                    next += 1;
                    if stages.get(next).is_some_and(|(_, entry)| *entry == Some(specular)) {
                        next += 1;
                    }
                }
            }
            // Every frustum layer has its mask before it, after its light's albedo.
            for (at, _) in stages.iter().enumerate().filter(|(_, (_, entry))| *entry == Some(frustum)) {
                let before = stages[..at].iter().rev()
                    .find(|(_, entry)| masks(*entry) || *entry == Some(layer_entry(Dx9Layer::LightAlbedo)))
                    .map(|(_, entry)| *entry);
                assert!(before.is_some_and(masks), "{scenario}: a frustum layer without its mask: {ids:?}");
            }
            let self_illumination = ids.iter().rposition(|id| *id == StageId::SelfIllumination).expect("self-illumination");
            // The solid layers' `LightAlbedo` into the texaccum target, before
            // the lightmap, is not the light's: only its scissored stages are.
            let first = of_light.iter().position(|own| *own).expect("a light stage");
            let last = of_light.iter().rposition(|own| *own).expect("a light stage");
            assert!(self_illumination < first, "{scenario}: {ids:?}");
            assert!(ids.iter().position(|id| *id == StageId::Transparents).is_none_or(|transparents| last < transparents), "{scenario}: {ids:?}");
        }
    }
}
