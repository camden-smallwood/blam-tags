// What `items/weapon_definitions` needs beyond the definitions: included by the
// build script in the generated module, in place of these types' shells.

/// Halo 2's barrel repeats `acceleration time`, `deceleration time`, `minimum
/// error` and `error angle` once per section — firing, error, dual weapon
/// error, projectile, angle change (recoil) — where Halo 3 on gives each
/// section its own struct or name. By name alone the merge pairs Halo 2's first
/// (rate of fire) with Halo 3's angle change; these say which repeat is which,
/// and that Halo 2's firing, error and dual weapon error fields sit in the
/// barrel itself (`.`).
#[tag_definition(key = "b0b3d6523b423432725b12954a7144fc")]
#[tag(field = "firing", halo2 = ".")]
#[tag(field = "firing_error", halo2 = ".")]
#[tag(field = "dual_weapon_error", halo2 = ".")]
#[tag(field = "projectile_error_inner_cone_angle", halo2 = "minimumerror#1")]
#[tag(field = "error_angle_2", halo2 = "errorangle#1")]
#[tag(field = "angle_change_acceleration_time", halo2 = "accelerationtime#3")]
#[tag(field = "angle_change_deceleration_time", halo2 = "decelerationtime#3")]
// Times whose markup gives no unit (their help text says seconds), and the
// runtime rates tool fills from times (per second from Halo 3 on).
#[tag(field = "ejection_port_recovery_time", unit = "Seconds")]
#[tag(field = "illumination_recovery_time", unit = "Seconds")]
#[tag(field = "runtime_angle_change_acceleration_rate", unit = "PerSecond")]
#[tag(field = "runtime_angle_change_deceleration_rate", unit = "PerSecond")]
#[tag(field = "runtime_illumination_recovery_rate", unit = "PerSecond")]
#[tag(field = "runtime_ejection_port_recovery_rate", unit = "PerSecond")]
#[tag(field = "runtime_rate_of_fire_acceleration_rate", unit = "PerSecond")]
#[tag(field = "runtime_rate_of_fire_deceleration_rate", unit = "PerSecond")]
#[tag(field = "runtime_error_acceleration_rate", unit = "PerSecond")]
#[tag(field = "runtime_error_deceleration_rate", unit = "PerSecond")]
#[tag(field = "runtime_dual_wield_error_deceleration_rate", unit = "PerSecond")]
pub struct WeaponBarrelDefinition {}

/// Halo 2's error section: the second of its barrel's repeats.
#[tag_definition(key = "f57267b79747bb98cdc62bbc4ee1c343")]
#[tag(field = "error_acceleration_time", halo2 = "accelerationtime#1")]
#[tag(field = "error_deceleration_time", halo2 = "decelerationtime#1")]
pub struct WeaponBarrelFiringErrorStruct {}

/// Halo 2's dual weapon error section: the third of its barrel's acceleration
/// and deceleration times (its minimum error and error angle are the first).
#[tag_definition(key = "8d5bb4284c45122a54508fada573ed8c")]
#[tag(field = "dual_error_acceleration_time", halo2 = "accelerationtime#2")]
#[tag(field = "dual_error_deceleration_time", halo2 = "decelerationtime#2")]
#[tag(field = "runtime_dual_error_acceleration_rate", unit = "PerSecond")]
#[tag(field = "runtime_dual_error_deceleration_rate", unit = "PerSecond")]
pub struct WeaponBarrelDualWeaponErrorStruct {}

/// The power on/off velocities tool fills from the power times.
#[tag_definition(key = "66fbc6ffc84e908860918db9de7c0afa")]
#[tag(field = "runtime_weapon_power_on_velocity", unit = "PerSecond")]
#[tag(field = "runtime_weapon_power_off_velocity", unit = "PerSecond")]
pub struct WeaponDefinition {}

/// Halo CE's trigger: its recovery times (seconds, by their help text) and the
/// runtime rates tool fills per tick — `runtime_*_time` in Bungie's
/// `weapon_trigger_definition`, though they hold rates.
#[tag_definition(key = "halo1:triggers_struct")]
#[tag(field = "ejection_port_recovery_time", unit = "Seconds")]
#[tag(field = "illumination_recovery_time", unit = "Seconds")]
#[tag(field = "runtime_illumination_recovery_time", unit = "PerTick")]
#[tag(field = "runtime_ejection_port_recovery_time", unit = "PerTick")]
#[tag(field = "runtime_rate_of_fire_acceleration_time", unit = "PerTick")]
#[tag(field = "runtime_rate_of_fire_deceleration_time", unit = "PerTick")]
#[tag(field = "runtime_error_acceleration_time", unit = "PerTick")]
#[tag(field = "runtime_error_deceleration_time", unit = "PerTick")]
pub struct TriggersStruct {}

/// A runtime rate from a time: `1/time`, or 30 per second for a time of
/// (nearly) zero (Halo 3 tool `0x140DB9470`).
fn rate(time: crate::runtime::Seconds) -> crate::runtime::PerSecond {
    if time.get() <= 0.0001 { crate::runtime::PerSecond(30.0) } else { time.rate() }
}

impl WeaponDefinition {
    /// Tool's weapon postprocess: what tool computes when it loads a weapon,
    /// and so what the game reads, but loose tags don't hold. Decoding stays a
    /// faithful copy of the tag; this is a separate step, as tool runs it after
    /// loading and fixup (`tag_groups.cpp`). False: `game`'s isn't ported, and
    /// the runtime fields stay as the tag holds them.
    ///
    /// Ported for Halo CE, Halo 3 and ODST.
    pub fn postprocess(&mut self, game: ::blam_tags_core::game::GameId) -> bool {
        use ::blam_tags_core::game::GameId;
        match game {
            GameId::HaloCe => self.postprocess_halo1(),
            GameId::Halo3 | GameId::Halo3Odst => self.postprocess_halo3(),
            GameId::Halo2 | GameId::Halo2Amp | GameId::HaloReach | GameId::Halo4 | GameId::Halo5 | GameId::HaloCeSpeartest | GameId::CampaignEvolved => return false,
        }
        true
    }

    /// Halo 3 tool's weapon postprocess (`0x140DB9470`, ODST's too;
    /// `docs/object-simulator-research/w2/h3/tool_weapon_postprocess.txt`):
    ///
    /// - each magazine: `rounds reloaded` below 0 becomes the loaded maximum;
    ///   the loaded maximum is at least 0; the total maximum at least the loaded
    ///   maximum; the inventory maximum is total − loaded; the initial total is
    ///   at most the total maximum;
    /// - the zoom level count is clamped to 0–4;
    /// - power on/off velocity is `1/time` (1 for a time of 0);
    /// - each barrel: an invalid magazine index is NONE, 0 projectiles per shot
    ///   is 1, and every runtime rate is [`rate`] of its time.
    ///
    /// Not applied: tool also defaults the active camo ding to 0.1 when 0, but
    /// at an offset the research mapped onto Ares' layout without confirming
    /// the field.
    fn postprocess_halo3(&mut self) {
        for m in &mut self.magazines {
            if m.rounds_reloaded < 0 {
                m.rounds_reloaded = m.rounds_loaded_maximum;
            }
            m.rounds_loaded_maximum = m.rounds_loaded_maximum.max(0);
            m.rounds_total_maximum = m.rounds_total_maximum.max(m.rounds_loaded_maximum);
            m.rounds_inventory_maximum = Some(m.rounds_total_maximum - m.rounds_loaded_maximum);
            m.rounds_total_initial = m.rounds_total_initial.min(m.rounds_total_maximum);
        }
        self.zoom_level_count = self.zoom_level_count.clamp(0, 4);
        let velocity = |time: Option<crate::runtime::Seconds>| {
            let t = time.unwrap_or_default();
            Some(if t.get() == 0.0 { crate::runtime::PerSecond(1.0) } else { t.rate() })
        };
        self.runtime_weapon_power_on_velocity = velocity(self.weapon_power_on_time);
        self.runtime_weapon_power_off_velocity = velocity(self.weapon_power_off_time);
        let magazines = self.magazines.len();
        for b in self.barrels.iter_mut().flatten() {
            if b.magazine_index.index.is_some_and(|i| i as usize >= magazines) {
                b.magazine_index = crate::runtime::TagBlockIndex::new(None);
            }
            if b.projectiles_per_shot == 0 {
                b.projectiles_per_shot = 1;
            }
            if let Some(f) = &b.firing {
                b.runtime_rate_of_fire_acceleration_rate = Some(rate(f.rate_of_fire_acceleration_time));
                b.runtime_rate_of_fire_deceleration_rate = Some(rate(f.rate_of_fire_deceleration_time));
            }
            if let Some(e) = &b.firing_error {
                b.runtime_error_acceleration_rate = Some(rate(e.error_acceleration_time.unwrap_or_default()));
                b.runtime_error_deceleration_rate = Some(rate(e.error_deceleration_time));
            }
            if let Some(d) = &mut b.dual_weapon_error {
                d.runtime_dual_error_acceleration_rate = rate(d.dual_error_acceleration_time);
                d.runtime_dual_error_deceleration_rate = rate(d.dual_error_deceleration_time);
            }
            b.runtime_angle_change_acceleration_rate = Some(rate(b.angle_change_acceleration_time.unwrap_or_default()));
            b.runtime_angle_change_deceleration_rate = Some(rate(b.angle_change_deceleration_time.unwrap_or_default()));
            b.runtime_illumination_recovery_rate = Some(rate(b.illumination_recovery_time));
            b.runtime_ejection_port_recovery_rate = Some(rate(b.ejection_port_recovery_time));
        }
    }
}

/// A Halo CE runtime rate from a time: per tick, `(1/30)/time`, or 1 for a
/// time of (nearly) zero (CE tool `sub_4A5930`). Unlike Halo 3's per second.
fn rate_per_tick(time: crate::runtime::Seconds) -> crate::runtime::PerTick {
    // Tool's own expression; `(1/t)/30` differs in the last bit.
    if time.get() <= 0.0001 { crate::runtime::PerTick(1.0) } else { crate::runtime::PerTick((1.0 / 30.0) / time.get()) }
}

impl WeaponDefinition {
    /// Halo CE tool's weapon postprocess (`sub_4A5930`,
    /// `docs/object-simulator-research/w2-ce-weapons.md`): each magazine's
    /// `rounds reloaded` below 0 becomes its loaded maximum; each trigger's
    /// invalid magazine index is NONE, 0 projectiles per shot is 1, and its
    /// runtime rates — named `runtime_*_time` in Bungie's
    /// `weapon_trigger_definition` (HCEX) though they hold rates — are
    /// [`rate_per_tick`] of the illumination, ejection port, rate of fire and
    /// error times.
    fn postprocess_halo1(&mut self) {
        for m in &mut self.magazines {
            if m.rounds_reloaded < 0 {
                m.rounds_reloaded = m.rounds_loaded_maximum;
            }
        }
        let magazines = self.magazines.len();
        for t in self.triggers.iter_mut().flatten() {
            if t.magazine.index.is_some_and(|i| i as usize >= magazines) {
                t.magazine = crate::runtime::TagBlockIndex::new(None);
            }
            if t.projectiles_per_shot == 0 {
                t.projectiles_per_shot = 1;
            }
            t.runtime_illumination_recovery_time = rate_per_tick(t.illumination_recovery_time);
            t.runtime_ejection_port_recovery_time = rate_per_tick(t.ejection_port_recovery_time);
            // The trigger's first acceleration/deceleration pair is its rate of
            // fire's, the second its error's (`weapon_trigger_definition` +12,
            // +16, +56, +60).
            t.runtime_rate_of_fire_acceleration_time = rate_per_tick(t.acceleration_time);
            t.runtime_rate_of_fire_deceleration_time = rate_per_tick(t.deceleration_time);
            t.runtime_error_acceleration_time = rate_per_tick(t.acceleration_time_2);
            t.runtime_error_deceleration_time = rate_per_tick(t.deceleration_time_2);
        }
    }
}
