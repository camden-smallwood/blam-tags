//! Sampling authored animation frames.

use super::clip_poses::ClipPose;
use crate::game::game_time::AUTHORED_TICK_RATE;

/// One row of the preview's animation list.
#[derive(Debug, Clone)]
pub struct PreviewAnimationEntry {
    pub name: String,
    pub frame_count: u16,
    /// The JMA-family extension extraction writes this animation under
    /// (`JMA`, `JMO`, `JMR`, `JMRX`, …), as the row's label.
    pub kind: &'static str,
    /// False when the build kept no payload for this animation (a monolithic
    /// capture's unpaged resource, or a runtime-blend composite) — listed,
    /// but not selectable.
    pub playable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlaybackClock {
    WholeTicks { offset: u32 },
    SkyOverlay { phase: f32 },
    Loop,
    Once,
    Ratio(f32),
    Gear { start: f32, velocity: f32, wrap: f32 },
}

impl PlaybackClock {
    /// Two frame indices and the share of the second frame.
    pub fn at(&self, clip: &ClipPose, time: f64) -> (u16, u16, f32) {
        self.frames_at(clip.frames, clip.loop_frame, time)
    }

    /// Retain the fractional frame for the PCA track's independent frame
    /// count. Its high endpoint at a wrapping boundary is frame zero
    /// (Halo 4 MCC Sapien 0x1406A2520).
    pub(super) fn facial_frame(self, clip: &ClipPose, time: f64) -> Option<(f32, bool)> {
        let ticks = finite(time * f64::from(AUTHORED_TICK_RATE)).max(0.0);
        match self {
            Self::Once => Some((ticks.min(f64::from(clip.frames.saturating_sub(1))) as f32, false)),
            Self::Loop if clip.frames != 0 => {
                let count = f64::from(clip.frames);
                let start = f64::from(clip.loop_frame.min(clip.frames - 1));
                let frame = if ticks >= count { start + (ticks - count).rem_euclid(count - start) } else { ticks };
                Some((frame as f32, true))
            }
            Self::Loop | Self::WholeTicks { .. } | Self::SkyOverlay { .. } | Self::Ratio(_) | Self::Gear { .. } => None,
        }
    }

    fn frames_at(self, frames: u16, loop_frame: u16, time: f64) -> (u16, u16, f32) {
        if frames <= 1 {
            return (0, 0, 0.0);
        }
        let last = frames - 1;
        let count = f64::from(frames);
        let ticks = finite(time * f64::from(AUTHORED_TICK_RATE)).max(0.0);
        let position = match self {
            Self::WholeTicks { offset } => {
                // CE scenery's node pass selects a whole frame (0x4A7930).
                let frame = ((ticks.floor().rem_euclid(count) + f64::from(offset)) % count) as u16;
                return (frame, frame, 0.0);
            }
            Self::SkyOverlay { phase } => finite(f64::from(phase)).rem_euclid(1.0) * count,
            Self::Loop if ticks >= count => {
                let start = f64::from(loop_frame.min(last));
                start + (ticks - count).rem_euclid(count - start)
            }
            Self::Loop | Self::Once => ticks,
            Self::Ratio(ratio) => finite(f64::from(ratio)).clamp(0.0, 1.0) * f64::from(last),
            Self::Gear { start, velocity, wrap } => {
                let wrap = f64::from(wrap);
                let position = finite(f64::from(start) + f64::from(velocity) * time);
                if wrap > 0.0 && wrap.is_finite() {
                    position.rem_euclid(wrap).min(1.0) * f64::from(last)
                } else {
                    0.0
                }
            }
        };
        let a = (position as u16).min(last);
        let b = if a == last && matches!(self, Self::SkyOverlay { .. }) { 0 } else { (a + 1).min(last) };
        let share = if a == b { 0.0 } else { (position - f64::from(a)) as f32 };
        (a, b, share)
    }
}

fn finite(value: f64) -> f64 {
    if value.is_finite() { value } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratios_and_loop_boundary() {
        let (first, next, share) = PlaybackClock::Ratio(0.5).frames_at(2, 0, 0.0);
        assert_eq!((first, next), (0, 1));
        assert_eq!(share, 0.5);
        assert_eq!(PlaybackClock::Ratio(1.0).frames_at(21, 0, 0.0), (20, 20, 0.0));
        assert_eq!(PlaybackClock::Loop.frames_at(4, 2, 0.125), (3, 3, 0.0));
        assert_eq!(PlaybackClock::Loop.frames_at(4, 2, 0.15), (2, 3, 0.5));
    }

    #[test]
    fn ce_scenery_holds_a_frame_but_sky_blends_around_the_end() {
        assert_eq!(PlaybackClock::WholeTicks { offset: 9 }.frames_at(10, 0, 0.02), (9, 9, 0.0));
        let (a, b, share) = PlaybackClock::SkyOverlay { phase: 0.95 }.frames_at(10, 0, 0.0);
        assert_eq!((a, b), (9, 0));
        assert!((share - 0.5).abs() < 0.00001);
    }

    #[test]
    fn gears_wrap_the_ratio_before_converting_it_to_a_frame() {
        let clock = PlaybackClock::Gear { start: 0.0, velocity: 1.0, wrap: 0.75 };
        let (first, next, share) = clock.frames_at(4, 0, 0.5);
        assert_eq!((first, next, share), (1, 2, 0.5));
        assert_eq!(clock.frames_at(4, 0, 0.75), (0, 1, 0.0));
        assert_eq!(clock.frames_at(1, 0, 2.0), (0, 0, 0.0));
    }
}
