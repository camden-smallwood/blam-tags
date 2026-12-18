//! Wwise curves and the control clock (`wwise-runtime.md` §2 "Fade clock",
//! §5): segment shapes, graph evaluation, the dB conversion of scaled
//! parameter curves, and control-tick transitions that retarget from their
//! current value.
//!
//! The shapes and the evaluation are the research harness's
//! (`verify88.py` `fraction`, `raw_y`, `scaled`), checked there against the
//! native evaluator `0x1413802E0` and curve walker `0x14137F8C0` of both PC
//! tag-test builds.

use blam_tags::audio::wwise::hirc_records::{CurveScaling, CurveShape, GraphPoint};

/// The control clock's tick: `trunc(1024000 / rate)` milliseconds, 21 at
/// 48 kHz (`0x1413ABD10`). One tick passes per 1,024-frame output block.
pub const CONTROL_TICK_MS: u32 = 21;

/// A segment's progress `t ∈ [0, 1]` through `shape` (`verify88.py`
/// `fraction`). Shape 9 holds the left value; an unknown shape is linear.
pub fn fraction(t: f32, shape: CurveShape) -> f32 {
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let pi = std::f32::consts::PI;
    match shape {
        CurveShape::Log3 => 1.0 - (1.0 - t).powi(3),
        CurveShape::Sine => (pi * t / 2.0).sin(),
        CurveShape::Log1 => t * (3.0 - t) / 2.0,
        CurveShape::InvSCurve => {
            let v = (pi * t.min(1.0 - t)).sin() / 2.0;
            if t <= 0.5 { v } else { 1.0 - v }
        }
        CurveShape::Linear | CurveShape::Unknown(_) => t,
        CurveShape::SCurve => (1.0 - (pi * t).cos()) / 2.0,
        CurveShape::Exp1 => t * (1.0 + t) / 2.0,
        CurveShape::SineRecip => 1.0 - (pi * t / 2.0).cos(),
        CurveShape::Exp3 => t * t * t,
        CurveShape::Constant => 0.0,
    }
}

/// A curve's raw value at `x`: clamped to the end keys, the left key's
/// shape between two keys (`verify88.py` `raw_y`). `0` for no keys.
pub fn evaluate(points: &[GraphPoint], x: f32) -> f32 {
    let Some(first) = points.first() else { return 0.0 };
    if !x.is_finite() || x <= first.from {
        return first.to;
    }
    for pair in points.windows(2) {
        let (Some(a), Some(b)) = (pair.first(), pair.get(1)) else { continue };
        if x <= a.from {
            return a.to;
        }
        if x < b.from {
            let span = b.from - a.from;
            let t = if span > 0.0 { (x - a.from) / span } else { 1.0 };
            return a.to + (b.to - a.to) * fraction(t, a.interpolation);
        }
    }
    points.last().map_or(0.0, |p| p.to)
}

/// A parameter curve's value in its property's units: unscaled values as
/// stored; dB-scaled values (`CurveScaling::Db`) through the signed log
/// conversion of unmodified parameter curves (`verify88.py` `scaled`:
/// `±(−20·log10(1 − |v|))`, `±4096` at or past one). Other scalings are
/// returned as stored.
pub fn scaled(value: f32, scaling: CurveScaling) -> f32 {
    match scaling {
        CurveScaling::Db => {
            if !value.is_finite() || value.abs() >= 1.0 {
                4096.0f32.copysign(value)
            } else {
                (-20.0 * (1.0 - value.abs()).log10()).copysign(value)
            }
        }
        _ => value,
    }
}

/// A descending transition mirrors its shape (`0x1413FB660`: `8 − shape`,
/// except the symmetric 3 and 5).
pub fn mirrored(shape: CurveShape, descending: bool) -> CurveShape {
    if !descending {
        return shape;
    }
    match shape.raw() {
        3 | 5 => shape,
        raw @ 0..=8 => CurveShape::from_raw(8 - raw),
        _ => shape,
    }
}

/// Control ticks a transition of `ms` takes: `ceil(ms / 21)`
/// (`0x1413FB660`; Valhalla's 800 ms start is 39 ticks, its 1,200 ms stop
/// 58).
pub fn transition_ticks(ms: f32) -> u32 {
    if !ms.is_finite() || ms <= 0.0 {
        return 0;
    }
    let ms = ms.min(u32::MAX as f32 / 2.0) as u32;
    ms.div_ceil(CONTROL_TICK_MS)
}

/// A value moving to a target over whole control ticks along a curve
/// (`0x1413FB500`: the exact target is set when the last tick passes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transition {
    from: f32,
    to: f32,
    ticks: u32,
    elapsed: u32,
    shape: CurveShape,
}

impl Transition {
    /// A value standing still.
    pub fn fixed(value: f32) -> Self {
        Transition { from: value, to: value, ticks: 0, elapsed: 0, shape: CurveShape::Linear }
    }

    /// From `from` to `to` over `ms` along `curve` (mirrored when falling).
    pub fn new(from: f32, to: f32, ms: f32, curve: CurveShape) -> Self {
        Transition { from, to, ticks: transition_ticks(ms), elapsed: 0, shape: mirrored(curve, to < from) }
    }

    /// The value after `elapsed` ticks.
    pub fn value(&self) -> f32 {
        if self.ticks == 0 || self.elapsed >= self.ticks {
            return self.to;
        }
        let t = self.elapsed as f32 / self.ticks as f32;
        self.from + (self.to - self.from) * fraction(t, self.shape)
    }

    /// The value one tick from now, without moving.
    pub fn next_value(&self) -> f32 {
        let mut next = *self;
        next.step();
        next.value()
    }

    pub fn target(&self) -> f32 {
        self.to
    }

    pub fn is_done(&self) -> bool {
        self.elapsed >= self.ticks
    }

    /// Ticks left.
    pub fn remaining(&self) -> u32 {
        self.ticks.saturating_sub(self.elapsed)
    }

    /// One control tick.
    pub fn step(&mut self) {
        if self.elapsed < self.ticks {
            self.elapsed += 1;
        }
    }

    /// Head for `to` over `ms` from the current value (`0x1413AC100`, the
    /// tested current-value flag: music-runtime.md "Retargeting"). A
    /// same-direction request cannot extend the ticks left; a reversal
    /// takes the new duration.
    pub fn retarget(&mut self, to: f32, ms: f32, curve: CurveShape) {
        let current = self.value();
        let was_rising = self.to > self.from;
        let rises = to > current;
        let mut next = Transition::new(current, to, ms, curve);
        if !self.is_done() && was_rising == rises && self.to != self.from {
            next.ticks = next.ticks.min(self.remaining());
        }
        *self = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(from: f32, to: f32, shape: CurveShape) -> GraphPoint {
        GraphPoint { from, to, interpolation: shape }
    }

    #[test]
    fn shapes_hit_their_ends_and_known_midpoints() {
        for raw in 0..=8u32 {
            let shape = CurveShape::from_raw(raw);
            assert!(fraction(0.0, shape).abs() < 1e-6, "{shape:?}");
            assert!((fraction(1.0, shape) - 1.0).abs() < 1e-6, "{shape:?}");
        }
        assert!((fraction(0.5, CurveShape::Log1) - 0.625).abs() < 1e-6);
        assert!((fraction(0.5, CurveShape::Exp1) - 0.375).abs() < 1e-6);
        assert_eq!(fraction(0.7, CurveShape::Constant), 0.0);
    }

    #[test]
    fn graphs_clamp_and_take_the_left_shape() {
        let points = [p(0.0, 0.0, CurveShape::Linear), p(1.0, 10.0, CurveShape::Constant), p(2.0, 20.0, CurveShape::Linear)];
        assert_eq!(evaluate(&points, -1.0), 0.0);
        assert!((evaluate(&points, 0.5) - 5.0).abs() < 1e-6);
        // Shape 9 holds until the next key.
        assert_eq!(evaluate(&points, 1.5), 10.0);
        assert_eq!(evaluate(&points, 9.0), 20.0);
        assert_eq!(evaluate(&[], 1.0), 0.0);
    }

    #[test]
    fn transitions_tick_and_retarget_from_the_current_value() {
        // controls.md: a 100 ms linear RTPC transition 1 → 0.5 reads
        // 1, 0.9, 0.8, 0.7, 0.6, 0.5.
        let mut t = Transition::new(1.0, 0.5, 100.0, CurveShape::Linear);
        let mut seen = vec![t.value()];
        while !t.is_done() {
            t.step();
            seen.push(t.value());
        }
        let want = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5];
        assert_eq!(seen.len(), want.len());
        for (a, b) in seen.iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "{seen:?}");
        }
        assert_eq!(transition_ticks(800.0), 39);
        assert_eq!(transition_ticks(1200.0), 58);
        // A reversal starts where the value is and takes the new duration.
        let mut t = Transition::new(1.0, 0.0, 210.0, CurveShape::Linear);
        for _ in 0..3 {
            t.step();
        }
        let current = t.value();
        t.retarget(1.0, 84.0, CurveShape::Linear);
        assert!((t.value() - current).abs() < 1e-6);
        assert_eq!(t.remaining(), 4);
    }

    #[test]
    fn descending_shapes_mirror() {
        assert_eq!(mirrored(CurveShape::Log1, true), CurveShape::Exp1);
        assert_eq!(mirrored(CurveShape::SCurve, true), CurveShape::SCurve);
        assert_eq!(mirrored(CurveShape::Log1, false), CurveShape::Log1);
    }
}
