//! What each game's simulation does differently, as one value per game: the
//! part of its load rules the simulation reads ([`SimRules`]), and what its
//! loads do differently ([`LoadRules`]).

use crate::effects::particles::ParticleRules;

/// One game's simulation choices.
#[derive(Debug, Clone, Copy)]
pub struct SimRules {
    /// What its particles do differently.
    pub particles: ParticleRules,
    /// Whether an object's effect attachments carry their vectors, as
    /// Reach's do.
    pub effect_vectors: bool,
    /// Whether those vectors sit at the object's origin rather than the
    /// attachment's marker: Halo 3's `effect_new_looping` (Ares
    /// `effects.cpp:1602`) builds them from `object_get_origin`, and looks
    /// a location's name up among them even when it is the marker's.
    pub effect_vectors_at_origin: bool,
    /// Whether a vector's up is set in the world when the vector is made,
    /// not in the node's space when a location is built on it. Halo 4's
    /// `build_gravity_effect_vectors` (MCC sapien 0x140645570) sets each
    /// vector's up to `perpendicular3d` of its forward in the world
    /// (0x1406495B0), and `effect_marker_list_get_marker` (0x14064E210)
    /// turns the whole frame into the node's space; Halo 3's (halo3.dll
    /// 0x18014FE30) and Reach's (sapien 0x1405C0EE0) vectors carry a forward
    /// alone, whose up `perpendicular3d` gives in the node's space.
    pub effect_vector_up_in_world: bool,
    /// Whether an effect part naming another `effect` plays it. Halo 3's and
    /// ODST's `event_generate_part` has no case for one (MCC halo3.dll
    /// 0x180154288: `ltvl obje rwrd sefc snd! ligh beam char cntl decs jpt!`;
    /// Ares `effects.cpp:6528` warns "unsupported tag type"), so they leave
    /// it out; the others keep the preview's reading, untraced.
    pub effect_parts_play_effects: bool,
    /// Reach's beams and contrails: their sort bias, clock, exposure and step
    /// fade, and for a beam `effects__beam.hlsl`'s `sample_diffuse`
    /// (l.373–458), one texcoord, a `particle_alpha` of 1 and no palette
    /// shift, fading by its range.
    pub strip_terms: bool,
    /// Reach's screen effects: shown by `is_visible` (the 360's 0x83033AB0)
    /// to a viewer who is nobody's unit, with exposure deboost and bright and
    /// dark noise, and strict on their delay.
    pub screen_effect_terms: bool,
    /// ODST's `screen_effect_evaluate_falloff`: on a live object, an effect
    /// older than its `object falloff` field multiplies by a function nothing
    /// fills in, so does not show.
    pub screen_object_falloff: bool,
    /// Halo 3's and ODST's `submit_object_attachments` (Ares
    /// `render_objects.cpp` 1793-1801): a lens flare attachment whose marker
    /// is empty or `root` hangs once on node 0, whatever markers are named
    /// `root`. Reach's keeps its markers named `root` first.
    pub root_flare_on_node_zero: bool,
    /// How a gen3 bitmap's format and curve upload, where the game has its
    /// own table (Halo 4's); `None` goes by the format and the curve's sRGB.
    pub bitmap_texels: Option<fn(blam_tags::bitmap::BitmapFormat, blam_tags::bitmap::BitmapCurve) -> crate::bitmaps::bitmap_images::ImageTexels>,
    /// Whether `y8` and `ay8` upload as R8_UNORM, read in red alone: Halo 4's
    /// (`halo4_tag_test` 0x141B7E080), whose DirectX 11 views have no swizzle.
    pub luminance_as_red: bool,
    /// Whose tool lays out a render method's sources.
    pub render_method_dialect: blam_tags::render_method::dialect::RenderMethodDialect,
    /// Whether a render method takes its definition's version update and
    /// its reference shader before it resolves, as Reach's tool does.
    pub reference_shaders: bool,
    /// Reach's light volume postprocess: circular albedo, depth fade, LOD and
    /// precompiled profiles.
    pub light_volume_terms: bool,
    /// A light volume's definition read the game's own way: Halo 4's, through
    /// its `actual material`.
    pub light_volume_reader: Option<LightVolumeReader>,
    /// A Halo 4 tracer's `actual material` resolved to what draws it (a
    /// renderer's compiled pass); `None` leaves every tracer unresolved.
    pub tracer_material: Option<TracerMaterialReader>,
}

/// A light volume system's definition read from its element.
pub type LightVolumeReader =
    fn(&crate::tag_files::tag_loader::TagLoader, blam_tags::TagStruct<'_>) -> Option<crate::effects::light_volumes::Gen3VolumeDefinition>;

/// A Halo 4 tracer's material resolved through the load's loader.
pub type TracerMaterialReader = fn(
    &crate::tag_files::tag_loader::TagLoader,
    &blam_tags::material::Material,
) -> Result<Box<dyn crate::tag_files::extension::Extension>, String>;

impl SimRules {
    /// A game's with none of its own.
    pub const DEFAULT: Self = Self {
        particles: ParticleRules::DEFAULT,
        effect_vectors: false,
        effect_vectors_at_origin: false,
        effect_vector_up_in_world: false,
        effect_parts_play_effects: true,
        strip_terms: false,
        screen_effect_terms: false,
        screen_object_falloff: false,
        root_flare_on_node_zero: false,
        bitmap_texels: None,
        luminance_as_red: false,
        render_method_dialect: blam_tags::render_method::dialect::RenderMethodDialect::Halo3,
        reference_shaders: false,
        light_volume_terms: false,
        light_volume_reader: None,
        tracer_material: None,
    };
}

/// One game's load choices, flag by flag: what a load of an object or model
/// does differently by game, beside its simulation's ([`SimRules`]).
#[derive(Debug, Clone, Copy)]
pub struct LoadRules {
    /// Whether a unit holds the settings' weapons and its variants attach
    /// their children: every game past Halo CE.
    pub unit_weapons: bool,
    /// Whether a held weapon places the hands by the graph's legacy
    /// `weapon ik`. Halo 4's graphs use data-driven animation, which places
    /// them by IK sets and chains (`biped_postprocess_node_matrices`, X360
    /// 0x84B1A738).
    pub legacy_weapon_ik: bool,
    /// Whether a variant's NONE instance group shows every instance, as Reach
    /// and Halo 4 (the 360's 0x8325C1B8) do.
    pub none_instance_takes_all: bool,
    /// The hand marker a unit names for a weapon of its own, before its
    /// `right_hand_node` / `left_hand_node`: Halo 4's `weapon specific
    /// markers`.
    pub weapon_hand_marker: Option<WeaponHandMarker>,
    /// Whether the unit's IK reaches for its held weapon's markers where they
    /// ride: Reach's IK chains and Halo 4's IK sets.
    pub ik_markers_on_weapons: bool,
    /// Whether a load resolves its materials to textures. The kits it was
    /// checked against: H3EK's, H3ODSTEK's and HREK's render-method shaders,
    /// Halo 4's, Halo 2's template-and-parameters `shader`, and Halo CE's
    /// model and environment shaders. Other kits may share a tag container
    /// generation, but that alone does not make their texture path supported.
    pub textures: bool,
}

/// A unit's own hand marker for a weapon: the unit, the weapon, and whether
/// it goes in the left hand.
pub type WeaponHandMarker = fn(&blam_tags::TagFile, &blam_tags::TagFile, bool) -> Option<String>;

impl LoadRules {
    /// A game with none of its own: what the shared readers do unless told.
    pub const DEFAULT: Self = Self {
        unit_weapons: false,
        legacy_weapon_ik: true,
        none_instance_takes_all: false,
        weapon_hand_marker: None,
        ik_markers_on_weapons: false,
        textures: false,
    };
}

impl LoadRules {
    /// `game`'s loads' rules: Halo 2 Anniversary's are Halo 4's; none of
    /// their own for Campaign Evolved, Halo 5 or a game the source does not
    /// name.
    pub fn of_game(game: Option<blam_tags::game::GameId>) -> &'static LoadRules {
        use blam_tags::game::GameId;
        match game {
            Some(GameId::HaloCe) => &HALO1_LOAD_RULES,
            Some(GameId::Halo2) => &crate::game::game_rules_halo2::HALO2_LOAD_RULES,
            Some(GameId::Halo3 | GameId::Halo3Odst) => &HALO3_LOAD_RULES,
            Some(GameId::HaloReach) => &REACH_LOAD_RULES,
            Some(GameId::Halo4 | GameId::Halo2Amp) => &HALO4_LOAD_RULES,
            _ => &LoadRules::DEFAULT,
        }
    }
}

/// Halo 3's and ODST's loads: a unit holds its weapons, and materials resolve
/// to textures.
pub const HALO3_LOAD_RULES: LoadRules = LoadRules { unit_weapons: true, textures: true, ..LoadRules::DEFAULT };

impl SimRules {
    /// `game`'s rules (none of its own for Halo CE, Campaign Evolved, a game
    /// the source does not name, or one without).
    pub fn of_game(game: Option<blam_tags::game::GameId>) -> &'static SimRules {
        use blam_tags::game::GameId;
        match game {
            Some(GameId::Halo2) => &crate::game::game_rules_halo2::HALO2_SIM_RULES,
            Some(GameId::Halo3) => &HALO3_SIM_RULES,
            Some(GameId::Halo3Odst) => &ODST_SIM_RULES,
            Some(GameId::HaloReach) => &REACH_SIM_RULES,
            Some(GameId::Halo4) => &HALO4_SIM_RULES,
            Some(GameId::Halo2Amp) => &HALO2AMP_SIM_RULES,
            _ => &SimRules::DEFAULT,
        }
    }
}

/// Halo 3's simulation, which ODST's starts from.
pub const HALO3_SIM_RULES: SimRules = SimRules {
    particles: ParticleRules {
        system_streams: true,
        orphan_flags: true,
        rolls_event_times: true,
        // `effect_real_random_range` (MCC halo3.dll 0x18014EAC0) multiplies
        // by the f32 1/65535; every effect seed `cvttss2si`'s into 64 bits
        // (0x180150118 …); ODST's alike (atlas_tag_test 0x140498030).
        effect_draws_by_product: true,
        // `effect_postprocess` → `effect_validate_events` (MCC tool.exe
        // 0x140A82D60): an acceleration or a `jpt!`/`obje`/`char` part sets
        // flag 0x800, the global seed for the effect's timing draws.
        deterministic_parts: true,
        // The same postprocess deletes `disabled for debugging` events,
        // parts and systems (`effect_validate_events` 0x140A82D60).
        scrubs_disabled: true,
        // `effect_postprocess` (MCC halo3_sapien 0x1405BFAF0; ODST's
        // 0x140645E30) works every emitter's bounding radius out again
        // (`calc_bounding_radius`, 0x1406CC880; ODST's 0x1407538A0).
        recomputes_emitter_radius: true,
        // `calc_lod_amount` keeps `LOD in` and divides only the band above
        // it by `x_distance_lod_scale` (halo3.dll 0x180225298, halo3_sapien
        // 0x1406CC9F0).
        lod_scaling: crate::effects::particles::LodScaling::Band,
        ..ParticleRules::DEFAULT
    },
    root_flare_on_node_zero: true,
    // `effect_new_looping`'s `up`/`gravity` vectors, at the object's origin.
    effect_vectors: true,
    effect_vectors_at_origin: true,
    // `event_generate_part` makes no `effect` part.
    effect_parts_play_effects: false,
    ..SimRules::DEFAULT
};

/// ODST's simulation: Halo 3's, but for its screen effects' object falloff
/// and its still particles.
pub const ODST_SIM_RULES: SimRules = SimRules {
    particles: ParticleRules {
        only_facing_still_particles_move: true,
        // `calc_lod_amount` scales the whole distance, even with
        // `lod same in splitscreen` (Sapien 0x140753A10, atlas_tag_test 0x14067F900).
        lod_scaling: crate::effects::particles::LodScaling::ScaledDistance,
        ..HALO3_SIM_RULES.particles
    },
    screen_object_falloff: true,
    ..HALO3_SIM_RULES
};

/// Reach's loads: a unit holds its weapons, a `none` instance takes every
/// permutation, its weapons carry IK markers, and materials resolve to
/// textures.
pub const REACH_LOAD_RULES: LoadRules = LoadRules {
    unit_weapons: true,
    none_instance_takes_all: true,
    ik_markers_on_weapons: true,
    textures: true,
    ..LoadRules::DEFAULT
};

/// Reach's simulation.
pub const REACH_SIM_RULES: SimRules = SimRules {
    particles: REACH_PARTICLES,
    effect_vectors: true,
    // `effect_new_looping` (X 0x82EA77B8) builds them at the object's origin.
    effect_vectors_at_origin: true,
    strip_terms: true,
    screen_effect_terms: true,
    render_method_dialect: blam_tags::render_method::dialect::RenderMethodDialect::Reach,
    reference_shaders: true,
    light_volume_terms: true,
    ..SimRules::DEFAULT
};

/// Reach's particles, whose simulation Halo 4's takes on with terms of its
/// own.
pub const REACH_PARTICLES: ParticleRules = ParticleRules {
    later_render_method: true,
    only_facing_still_particles_move: true,
    system_streams: true,
    rolls_event_times: true,
    // `s_effect_scrubber::build_flags` (the 360's 0x83082A30, from
    // `effect_postprocess`) makes a duration that can be 0 a tick (1/30 s),
    // as Halo 3's postprocess does; `fix_events` (0x830844C8) is empty.
    bakes_event_durations: true,
    // `c_particle_system::create` (the 360's 0x82ECE4D0) sets the
    // die-when-orphaned bit for `particles die when effect ends` or
    // `particles freeze when offscreen`, as Halo 3's does, and
    // `event_create_particle_systems` (0x82EB1AF0) passes the event's flag.
    orphan_flags: true,
    scrubs_disabled: true,
    relocates_unplaced_parts: true,
    deterministic_parts: true,
    deterministic_lights: true,
    effect_draws_by_product: true,
    draws_newest_first: true,
    ..REACH_AND_HALO4_PARTICLES
};

/// What Reach's particles and Halo 4's share.
pub const REACH_AND_HALO4_PARTICLES: ParticleRules = ParticleRules {
    postprocess_seeds: true,
    cheap_shader: true,
    adds_at_illum: true,
    later_look: true,
    card_lerps: true,
    random_volume_velocities: true,
    scales_axes: true,
    // Reach's and Halo 4's collision heap and look-ahead collider (Halo 4's
    // X360 `s_particle_heap::insert` 0x831EBB50, `get_particle_priority`
    // 0x82B2B178, `collide_particle` 0x82B0D148, defaults 0x86DD4140: as
    // Reach's; H4-FX-AUDIT's read).
    collision_budget: true,
    bakes_event_durations: false,
    ..ParticleRules::DEFAULT
};

/// Halo 4's loads: a unit holds its weapons (a `weapon specific markers`
/// entry naming the hand's marker first), a `none` instance takes every
/// permutation, its weapons carry IK markers, and materials resolve to
/// textures.
pub const HALO4_LOAD_RULES: LoadRules = LoadRules {
    unit_weapons: true,
    legacy_weapon_ik: false,
    none_instance_takes_all: true,
    weapon_hand_marker: Some(crate::units::units_halo4::weapon_specific_marker),
    ik_markers_on_weapons: true,
    textures: true,
};

/// Halo 4's particles: Reach's simulation, with terms of its own. A
/// material's read is the host's ([`ParticleRules::read_material`]).
pub const HALO4_PARTICLES: ParticleRules = ParticleRules {
    read_emitter_terms: Some(crate::effects::particles::emitter_terms_halo4::read_h4_emitter_terms),
    cheap_turbulence_types: true,
    cheap_type_offset: 128,
    cheap_needs_event_duration: false,
    swarm_avoidance_layer: Some(27),
    ..REACH_AND_HALO4_PARTICLES
};

/// Halo 4's simulation. Its particle materials and light volume
/// definitions resolve through the host's material hooks
/// (`read_material`, `light_volume_reader`).
pub const HALO4_SIM_RULES: SimRules = SimRules {
    particles: HALO4_PARTICLES,
    // `effect_new_looping` (X 0x82F08FB0): `up`/`gravity` at the object's origin,
    // looked up before markers (`effect_build_locations` 0x82F0F9D0).
    effect_vectors: true,
    effect_vectors_at_origin: true,
    // Their up set in the world (`build_gravity_effect_vectors`, MCC
    // sapien 0x140645570; `effect_marker_list_get_marker` 0x14064E210).
    effect_vector_up_in_world: true,
    bitmap_texels: Some(crate::bitmaps::bitmap_images::ImageTexels::of_halo4),
    luminance_as_red: true,
    // Halo 4's tag_test lays a template under a shader as Reach's tool
    // does (`get_reference_shader`, 0x14087ABE0).
    reference_shaders: true,
    ..SimRules::DEFAULT
};

/// Halo 2 Anniversary multiplayer's simulation: Halo 4's (its engine), but
/// its effect postprocess bakes an event's duration that can be 0 to a tick,
/// as Halo 3's does (halo2a_tag_test `sub_1403ABE40`, read for the
/// low-severity audit, 41ee870c), where Halo 4's `fix_events` is empty.
pub const HALO2AMP_SIM_RULES: SimRules = SimRules {
    particles: ParticleRules { bakes_event_durations: true, ..HALO4_PARTICLES },
    ..HALO4_SIM_RULES
};

/// Halo CE's game tick rate: `sub_57F980` (game_time.c) steps `floor((carry
/// + dt) · speed · 30)` ticks a frame, objects and their functions once a
/// tick, effects with dt 1/30 (`ida_q_halo1.md` §4).
pub const HALO1_TICK_RATE: f32 = 30.0;

/// MCC's game tick rate for Halo 2, Halo 3, ODST, Reach, Halo 4 and Halo 2
/// Anniversary multiplayer: each
/// game's `game_options_new` writes `game_options.game_tick_rate` beside
/// `k_initial_random_seed` (30888), and every one writes 60
/// (`ida_q2_tickrate.md`): Halo 2 `0x46A5C0` (halo2_tag_test; options +8 =
/// `sub_4258D0()`, the vblank rate 60), Halo 3 `0x1800EF66C` (halo3.dll;
/// `override ? override : 60`, the override byte `0x180B1887A` never
/// written), ODST `0x140390180` (atlas_tag_test; `60 / interval`, the
/// interval 1 but for a debug setter), Reach `0x180057B6C` (haloreach.dll;
/// an immediate 60, which the MCC launch `0x18040A81C` keeps), Halo 4
/// `0x14052E600` (sapien; `(int)(sub_140BD2530() + 0.5) / interval`, 60 /
/// 1, `ida_q_halo4.md` §2). `game_time_initialize` makes `tick_length = 1 /
/// rate` (Halo 2 `0x4CF680`, Reach `sub_18005C338`, Ares `game_time.cpp:266`).
/// Halo 2 Anniversary multiplayer: `game_options_new` `0x14013ABE0`
/// (halo2a_tag_test; options +12 = `sub_1400B9F60()`, `round(60.0)`, 60 if
/// not positive; `game_tick_rate_scalar_get` `sub_1400C5950` = rate / 30;
/// `ida_q3.md` §1).
/// The Xbox builds ran 30; MCC's Halo 2, ODST and Halo 2 Anniversary MP
/// game dlls are not in the kits, so for those the tag_test builds stand in.
pub const MCC_TICK_RATE: f32 = 60.0;

/// `game`'s game tick rate: Halo CE 30; Halo 2, Halo 3, ODST, Reach, Halo 4
/// and Halo 2 Anniversary multiplayer MCC's 60 ([`MCC_TICK_RATE`]). `None`
/// for a game not read.
/// Every game's authored times stay 30 Hz units
/// ([`AUTHORED_TICK_RATE`](crate::game::game_time::AUTHORED_TICK_RATE)),
/// scaled by [`game_tick_rate_scalar`] where the game turns one into ticks
/// (Reach `sub_18005CB2C`: `round(s · 30) · (rate / 30)`), and its
/// animations play 30 frames a second at any rate.
pub fn game_tick_rate(game: blam_tags::game::GameId) -> Option<f32> {
    use blam_tags::game::GameId;
    match game {
        GameId::HaloCe => Some(HALO1_TICK_RATE),
        GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => Some(MCC_TICK_RATE),
        _ => None,
    }
}

/// `game_tick_rate_scalar` (Ares `game_time.cpp:711`, Reach `sub_18005CC0C`,
/// Halo 4 `0x140458ED0`): the game's ticks to an authored 30 Hz tick, an
/// integer (`rate / 30`), at least 1 here.
pub fn game_tick_rate_scalar(rate: f32) -> f32 {
    ((rate as i32) / 30).max(1) as f32
}

/// Which Halo 4-engine game a kit is, for the readers that need its own
/// definitions: Halo 2 Anniversary multiplayer (`halo2a_tag_test`, a direct
/// descendant of Halo 4's engine) or Halo 4 itself. Every Halo 4 path is
/// reached only for these two, so any other kit is Halo 4's.
pub fn halo4_engine_game(kit: Option<blam_tags::game::GameId>) -> blam_tags::game::GameId {
    use blam_tags::game::GameId;
    match kit {
        Some(GameId::Halo2Amp) => GameId::Halo2Amp,
        _ => GameId::Halo4,
    }
}

/// Whether `game` draws through the Halo 4 paths: Halo 4 and Halo 2
/// Anniversary multiplayer.
pub fn is_halo4_engine(game: blam_tags::game::GameId) -> bool {
    use blam_tags::game::GameId;
    matches!(game, GameId::Halo4 | GameId::Halo2Amp)
}

/// Halo CE's loads: an object names its gbxmodel and attaches nothing by the
/// later games' readers; materials resolve to textures.
pub const HALO1_LOAD_RULES: LoadRules = LoadRules { textures: true, ..LoadRules::DEFAULT };

#[cfg(test)]
mod tests {
    /// Halo 2 Anniversary multiplayer runs MCC's 60 (halo2a_tag_test
    /// `game_options_new` `0x14013ABE0`), a scalar of 2 over the authored
    /// 30. Control: Halo CE's 30.
    #[test]
    fn halo2_anniversary_mp_ticks_at_sixty() {
        use blam_tags::game::GameId;
        assert_eq!(super::game_tick_rate(GameId::Halo2Amp), Some(60.0));
        assert_eq!(super::game_tick_rate_scalar(60.0), 2.0);
        assert_eq!(super::game_tick_rate(GameId::HaloCe), Some(30.0), "control");
    }
}
