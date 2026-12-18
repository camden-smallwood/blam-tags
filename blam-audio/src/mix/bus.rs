//! Gain ramps and a world's buses (spec §8.2: "start a replacement ramp
//! from the current value"; dB, linear amplitude and cents stay separate).

use blam_sim::sound::sound_commands::Bus;

/// Below this many dB a gain is silence.
pub const SILENCE_DB: f32 = -96.0;

/// dB to linear amplitude; `0` at or below [`SILENCE_DB`] and for NaN.
pub fn db_to_linear(db: f32) -> f32 {
    if db.is_nan() || db <= SILENCE_DB {
        0.0
    } else {
        10f32.powf(db.min(48.0) / 20.0)
    }
}

/// Linear amplitude to dB; [`SILENCE_DB`] for silence.
pub fn linear_to_db(gain: f32) -> f32 {
    if gain.is_finite() && gain > 0.0 { (20.0 * gain.log10()).max(SILENCE_DB) } else { SILENCE_DB }
}

/// Milliseconds to mix frames at `MIX_RATE`, rounded, never negative.
pub fn ms_to_frames(ms: f32) -> u64 {
    if ms.is_finite() && ms > 0.0 { (f64::from(ms) * f64::from(crate::MIX_RATE) / 1000.0).round() as u64 } else { 0 }
}

/// A linear ramp of a linear gain, per mix frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ramp {
    value: f32,
    target: f32,
    /// Frames left in the ramp.
    remaining: u64,
}

impl Ramp {
    pub fn new(value: f32) -> Self {
        Ramp { value, target: value, remaining: 0 }
    }

    /// The value now.
    pub fn value(&self) -> f32 {
        self.value
    }

    pub fn target(&self) -> f32 {
        self.target
    }

    pub fn is_ramping(&self) -> bool {
        self.remaining > 0
    }

    /// Frames left in the ramp.
    pub fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Ramp from the current value to `target` over `frames` (0: at once).
    pub fn set(&mut self, target: f32, frames: u64) {
        let target = if target.is_finite() { target } else { 0.0 };
        self.target = target;
        self.remaining = frames;
        if frames == 0 {
            self.value = target;
        }
    }

    /// The value `n` frames from now, without moving.
    pub fn value_after(&self, n: u64) -> f32 {
        if self.remaining == 0 || n >= self.remaining {
            return self.target;
        }
        let t = n as f32 / self.remaining as f32;
        self.value + (self.target - self.value) * t
    }

    /// Move `n` frames forward.
    pub fn advance(&mut self, n: u64) {
        self.value = self.value_after(n);
        self.remaining = self.remaining.saturating_sub(n);
    }
}

/// Every bus, in a fixed order (indexes [`BusGains`]).
pub const BUSES: [Bus; 5] = [Bus::Scene, Bus::Ambience, Bus::Dialogue, Bus::Music, Bus::Audition];

/// A bus's index in [`BUSES`].
pub fn bus_index(bus: Bus) -> usize {
    match bus {
        Bus::Scene => 0,
        Bus::Ambience => 1,
        Bus::Dialogue => 2,
        Bus::Music => 3,
        Bus::Audition => 4,
    }
}

pub fn bus_label(bus: Bus) -> &'static str {
    match bus {
        Bus::Scene => "scene",
        Bus::Ambience => "ambience",
        Bus::Dialogue => "dialogue",
        Bus::Music => "music",
        Bus::Audition => "audition",
    }
}

/// One world's bus gains (linear, ramped).
#[derive(Debug, Clone)]
pub struct BusGains {
    pub ramps: [Ramp; 5],
}

impl Default for BusGains {
    fn default() -> Self {
        BusGains { ramps: [Ramp::new(1.0); 5] }
    }
}

impl BusGains {
    pub fn set(&mut self, bus: Bus, gain_db: f32, ramp_ms: f32) {
        if let Some(r) = self.ramps.get_mut(bus_index(bus)) {
            r.set(db_to_linear(gain_db), ms_to_frames(ramp_ms));
        }
    }

    pub fn get(&self, bus: Bus) -> &Ramp {
        // `bus_index` is always in range; fall back to Scene defensively.
        self.ramps.get(bus_index(bus)).unwrap_or(&self.ramps[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_replacement_ramp_starts_from_the_current_value() {
        let mut r = Ramp::new(1.0);
        r.set(0.0, 100);
        r.advance(50);
        assert!((r.value() - 0.5).abs() < 1e-6);
        r.set(1.0, 10);
        assert!((r.value() - 0.5).abs() < 1e-6);
        r.advance(10);
        assert_eq!(r.value(), 1.0);
        assert!(!r.is_ramping());
    }

    #[test]
    fn db_round_trip() {
        assert!((db_to_linear(-6.0206) - 0.5).abs() < 1e-4);
        assert_eq!(db_to_linear(-120.0), 0.0);
        assert!((linear_to_db(0.5) + 6.0206).abs() < 1e-3);
    }
}
