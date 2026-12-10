//! `c_spectral_curve` (Ares `sky_atm/sky_math.cpp`): a curve over wavelength
//! through evenly spaced control points, sampled with Catmull-Rom between
//! interior points, linearly in the first and last interval, and clamped
//! outside.
//!
//! Arithmetic follows Halo 3 MCC `tool.exe` `0x140C0A940` (`get_value`) and
//! `0x140C0AC10` (`set`) operation for operation in `f32`, so the β vectors
//! built from it match tool's to the bit wherever the compiler keeps the order.

/// A curve's control points: `(wavelength, value)`.
#[derive(Debug, Clone, Default)]
pub struct SpectralCurve {
    points: Vec<(f32, f32)>,
}

impl SpectralCurve {
    /// `c_spectral_curve::set(start, end, value, count)`: point `i` sits at
    /// `i · ((end − start) / (count − 1)) + start`.
    pub fn new(start: f32, end: f32, values: &[f32]) -> SpectralCurve {
        let step = (end - start) / (values.len() as f32 - 1.0);
        let points = values.iter().enumerate().map(|(i, &v)| (i as f32 * step + start, v)).collect();
        SpectralCurve { points }
    }

    /// `c_spectral_curve::get_value(wave_length)`.
    pub fn get_value(&self, wave_length: f32) -> f32 {
        let p = &self.points;
        let n = p.len();
        if n == 0 {
            return 0.0;
        }
        if wave_length >= p[n - 1].0 {
            return p[n - 1].1;
        }
        if wave_length <= p[0].0 {
            return p[0].1;
        }
        // The interval holding the wavelength; 0 when none does (tool's loop
        // leaves its index at 0).
        let start = (0..n - 1).find(|&i| wave_length >= p[i].0 && wave_length < p[i + 1].0).unwrap_or(0);
        let x0 = p[start].0;
        let t = if wave_length - x0 > 0.000_01 { (wave_length - x0) / (p[start + 1].0 - x0) } else { 0.0 };
        if start == 0 || start >= n - 2 {
            // XMVectorLerp: (v1 − v0)·t + v0.
            (p[start + 1].1 - p[start].1) * t + p[start].1
        } else {
            // XMVectorCatmullRom with tool's weights.
            let t2 = t * t;
            let t3 = t2 * t;
            let w0 = ((t2 + t2) - t3 - t) * 0.5;
            let w1 = ((t3 * 3.0) - t2 * 5.0 + 2.0) * 0.5;
            let w2 = ((t2 * 4.0) - t3 * 3.0 + t) * 0.5;
            let w3 = (t3 - t2) * 0.5;
            (p[start].1 * w1 + p[start - 1].1 * w0) + (p[start + 1].1 * w2 + p[start + 2].1 * w3)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SpectralCurve;

    #[test]
    fn clamps_outside_and_lerps_at_the_ends() {
        let c = SpectralCurve::new(0.0, 4.0, &[1.0, 2.0, 4.0, 8.0, 16.0]);
        assert_eq!(c.get_value(-1.0), 1.0);
        assert_eq!(c.get_value(5.0), 16.0);
        // First interval: linear.
        assert_eq!(c.get_value(0.5), 1.5);
        // Last interval (start = n − 2): linear.
        assert_eq!(c.get_value(3.5), 12.0);
        // Interior: Catmull-Rom passes through its control points and is
        // not the straight line between them.
        assert_eq!(c.get_value(2.0), 4.0);
        let mid = c.get_value(1.5);
        assert!((mid - 3.0).abs() > 0.01, "Catmull-Rom equals the lerp: {mid}");
        // The Catmull-Rom value at t = 0.5 of [1, 2, 4, 8].
        assert!((mid - 2.8125).abs() < 1e-6, "{mid}");
    }
}
