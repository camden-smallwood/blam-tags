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
pub struct WeaponBarrelDualWeaponErrorStruct {}
