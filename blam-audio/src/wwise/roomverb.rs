//! Wwise RoomVerb (`0x760003`) as Halo 4 and Halo 2 Anniversary
//! multiplayer run it: a port of the plug-in's native code in
//! `halo4_tag_test` (H2AMP's routines are the same `0x2950` lower; both
//! builds rendered byte-identical outputs for every preset, mono and
//! stereo).
//!
//! | Native | What |
//! |---|---|
//! | `0x14145B8A0` | parameter load: levels `10^(dB/20)`, the late level `10^(dB/20 − .15)` |
//! | `0x14145C990` | init: aux dry zeroing (`0x14145C9F1`), DC filters, the set-up below |
//! | `0x1414615A0`, `0x14145C200`/`C350`/`C4A0`, `0x1414551C0`, `0x14140C990` | tone filters: instances by position, coefficient design, four-sample block matrices |
//! | `0x1414611F0`, `0x14145BDE0`, `0x14145C090`, `0x141462B90`, `0x141462AF0`, `0x141462A30` | reverb units: delay spread, primes, unit input delays, damping |
//! | `0x141460F70`, `0x1414610F0`, `0x141461C40` | early reflections: pre-delay, pattern taps (table `0x141E9A3D0`) |
//! | `0x141461550` | reverb pre-delay |
//! | `0x14145BBD0`, `0x1414623D0` | diffusion all-passes |
//! | `0x141460B50` | reset |
//! | `0x14145C720` → `0x14145D270` | process: masks 3 and 4 (stereo, mono) |
//! | `0x14145C720` → `0x14145EC30` / `0x14145FA20` | process: masks `0x3F` (5.1) and `0x63F` (7.1), the game's aux-bus masks on surround outputs |
//! | `0x141462CD0`, `0x141461040` | surround: the three-output unit kernel, the rear early reflections' front-back delay |
//! | `0x1414619A0`/`0x141463C40`, `0x1414627D0`, `0x1414628A0`, `0x141461F40`, `0x141462440`, `0x141460D20`, `0x141463710`, `0x141462640`, `0x141456D90` | input downmix and filters, delays, early reflections, diffusion, units, DC filters, output mix |
//!
//! Single-precision arithmetic in the native order throughout, including
//! the paths whose rounding differs: the reverb unit's four-sample and
//! one-sample paths, the tone filter's block matrix and scalar recurrence,
//! the output mix's constant and ramped forms. The process call works in
//! 256-frame chunks as the native's does; the unit kernel's choice of path
//! depends on those chunk boundaries, so callers must keep them (see
//! [`crate::wwise::aux_reverb`]).
//!
//! **Parameter changes** ([`RoomVerb::set_param`], [`RoomVerb::set_params`]).
//! The plug-in's parameter object takes a write by id (`0x14145B200`, the
//! RTPC path) or a whole block (`0x14145B8A0`), stores it at once (levels
//! converted to amplitude there) and marks one of two flags; the next
//! process call (`0x14145C720`) acts on them before rendering:
//!
//! | Flag | Ids | What the process call does |
//! |---|---|---|
//! | structural (+154) | 0–4, 12–14, 20–22, 26, 27, 31, 32, 40, 41 | `0x14145CD70`: compares the parameters with the copy it built from and rebuilds only what differs, each piece cleared: the units (density, shape, count), the early reflections, their pre-delay, rear delays and the tone filters (reflections on/off), the rear delays (front-back delay), the reverb pre-delay, the reflections and their pre-delay (pattern, room size), the tone filters (tone on/off, positions), a tone filter's coefficients only (its curve) |
//! | smoothed (+88) | 10, 11, 15, 16, 23–25, 28–30, 33–35, 50–53, 60–62 | `0x141460920`: decay or HF damping recompute every unit's line filters (`0x141462980`, histories kept); diffusion recomputes the four all-pass gains; a filter's gain, frequency or Q its coefficients (`0x14145C200`/`C350`/`C4A0`, history kept); an auxiliary instance's dry level is zeroed again |
//! | none | 100–110 (the tuning) | stored; used by the next rebuild that reads them |
//!
//! Levels and width are not rebuilt: the output mix ramps each chunk from
//! the previous chunk's values to the parameter object's (`0x14145D270`
//! keeps `+412…+420` per chunk, `0x14145EC30` also `+396…+408`; the width's
//! previous value is the last call's, `+356`), so a change ramps over the
//! first chunk after it. The input center and LFE levels are read by the
//! downmix as they stand (`0x1414619A0`). A rebuild that fails (an
//! early-reflection buffer past 65,535 samples, a pattern past the table, no
//! units) returns before rendering: the call leaves the buffer as it came
//! and the flag stays set (`0x14145C720` returns `0x14145CD70`'s nonzero
//! result before the kernels).

use super::matrix_reverb::{ReturnLayout, db_to_amplitude};
use super::roomverb_patterns::ER_PATTERNS;

/// The native's process chunk (`0x14145D270`).
pub const CHUNK: usize = 256;

/// The diffusion coefficients' step and ceiling, `0.61803001`
/// (`0x141E9AC54`).
const DIFFUSION_STEP: f32 = f32::from_bits(0x3F1E_3737);
/// The output mix's center gain and width offset, `0.70710599`
/// (`0x141E9AC58`; not the designer's `0.70710677`).
const CENTER: f32 = f32::from_bits(0x3F35_04E6);

/// An early-reflection side's `(time ms, gain)` taps.
type Taps = Vec<(f32, f32)>;

/// The RoomVerb block (186 bytes) as `0x14145B8A0` loads it.
#[derive(Debug, Clone, PartialEq)]
pub struct RoomVerbParams {
    pub decay_s: f32,
    pub hf_damping: f32,
    /// Percent.
    pub diffusion: f32,
    /// Degrees.
    pub stereo_width: f32,
    /// `(gain dB, frequency Hz, Q)` of the three tone filters.
    pub filters: [[f32; 3]; 3],
    /// dB: front, rear, center, LFE, dry, early reflections, reverb.
    pub front_db: f32,
    pub rear_db: f32,
    pub center_db: f32,
    pub lfe_db: f32,
    pub dry_db: f32,
    pub er_db: f32,
    pub reverb_db: f32,
    pub enable_er: bool,
    pub er_pattern: u32,
    pub reverb_delay_ms: f32,
    pub room_size: f32,
    pub er_front_back_delay_ms: f32,
    pub density: f32,
    pub room_shape: f32,
    pub reverb_units: u32,
    pub enable_tone: bool,
    /// `(position, curve)` of the three tone filters: position 0 off, 1
    /// early reflections, 2 after diffusion, 3 input.
    pub filter_routing: [[u32; 2]; 3],
    pub input_center_db: f32,
    pub input_lfe_db: f32,
    /// The eleven trailing controls: density delay min, max, random %,
    /// room shape min, max, diffusion delay scale %, diffusion delay max,
    /// diffusion delay random %, DC cut Hz, unit input delay ms, its random %.
    pub tuning: [f32; 11],
}

impl RoomVerbParams {
    /// Parse the bank block. `None` when it is shorter than 186 bytes.
    pub fn parse(blob: &[u8]) -> Option<Self> {
        let f = |at: usize| blob.get(at..at + 4).and_then(|b| <[u8; 4]>::try_from(b).ok()).map(f32::from_le_bytes);
        let u = |at: usize| blob.get(at..at + 4).and_then(|b| <[u8; 4]>::try_from(b).ok()).map(u32::from_le_bytes);
        let mut tuning = [0.0f32; 11];
        for (i, t) in tuning.iter_mut().enumerate() {
            *t = f(142 + i * 4)?;
        }
        let filter = |i: usize| -> Option<[f32; 3]> { Some([f(16 + i * 12)?, f(20 + i * 12)?, f(24 + i * 12)?]) };
        let routing = |i: usize| -> Option<[u32; 2]> { Some([u(110 + i * 8)?, u(114 + i * 8)?]) };
        Some(RoomVerbParams {
            decay_s: f(0)?,
            hf_damping: f(4)?,
            diffusion: f(8)?,
            stereo_width: f(12)?,
            filters: [filter(0)?, filter(1)?, filter(2)?],
            front_db: f(52)?,
            rear_db: f(56)?,
            center_db: f(60)?,
            lfe_db: f(64)?,
            dry_db: f(68)?,
            er_db: f(72)?,
            reverb_db: f(76)?,
            enable_er: *blob.get(80)? != 0,
            er_pattern: u(81)?,
            reverb_delay_ms: f(85)?,
            room_size: f(89)?,
            er_front_back_delay_ms: f(93)?,
            density: f(97)?,
            room_shape: f(101)?,
            reverb_units: u(105)?,
            enable_tone: *blob.get(109)? != 0,
            filter_routing: [routing(0)?, routing(1)?, routing(2)?],
            input_center_db: f(134)?,
            input_lfe_db: f(138)?,
            tuning,
        })
    }

    /// The late level as the loader converts it: an extra −3 dB
    /// (`10^(dB × .05 − .15)`).
    pub fn reverb_amplitude(&self) -> f32 {
        10f64.powf(f64::from((self.reverb_db * 0.05) - 0.15)) as f32
    }

    /// Write one parameter by the plug-in's id, as `0x14145B200` does:
    /// `value` is the four bytes the caller hands the plug-in. Floats are
    /// stored as they are (the levels as dB here; the native converts them
    /// to amplitude at the write, the same `10^(dB/20)` this crate applies
    /// when it reads them), integers as the four bytes' `u32` and the two
    /// switches as the first byte's truth: the native copies the bytes
    /// with no conversion, so a float handed to an integer id is its bit
    /// pattern there too. Which flag the write marks is the native's (see
    /// the module table).
    pub fn set_param(&mut self, id: u16, value: [u8; 4]) -> ParamWrite {
        let f = f32::from_le_bytes(value);
        let u = u32::from_le_bytes(value);
        let on = value[0] != 0;
        let (target_f, target_u): (Option<&mut f32>, Option<&mut u32>) = match id {
            0 => (None, Some(&mut self.er_pattern)),
            1 => (Some(&mut self.reverb_delay_ms), None),
            2 => (Some(&mut self.room_size), None),
            3 => (Some(&mut self.er_front_back_delay_ms), None),
            4 => {
                self.enable_er = on;
                return ParamWrite::Structural;
            }
            10 => (Some(&mut self.decay_s), None),
            11 => (Some(&mut self.hf_damping), None),
            12 => (Some(&mut self.density), None),
            13 => (Some(&mut self.room_shape), None),
            14 => (None, Some(&mut self.reverb_units)),
            15 => (Some(&mut self.diffusion), None),
            16 => (Some(&mut self.stereo_width), None),
            20 => {
                self.enable_tone = on;
                return ParamWrite::Structural;
            }
            21 | 22 | 26 | 27 | 31 | 32 => {
                let (filter, column) = match id {
                    21 => (0, 0),
                    22 => (0, 1),
                    26 => (1, 0),
                    27 => (1, 1),
                    31 => (2, 0),
                    _ => (2, 1),
                };
                (None, Some(&mut self.filter_routing[filter][column]))
            }
            23..=25 => (Some(&mut self.filters[0][usize::from(id - 23)]), None),
            28..=30 => (Some(&mut self.filters[1][usize::from(id - 28)]), None),
            33..=35 => (Some(&mut self.filters[2][usize::from(id - 33)]), None),
            40 => (Some(&mut self.input_center_db), None),
            41 => (Some(&mut self.input_lfe_db), None),
            50 => (Some(&mut self.front_db), None),
            51 => (Some(&mut self.rear_db), None),
            52 => (Some(&mut self.center_db), None),
            53 => (Some(&mut self.lfe_db), None),
            60 => (Some(&mut self.dry_db), None),
            61 => (Some(&mut self.er_db), None),
            62 => (Some(&mut self.reverb_db), None),
            100..=110 => (Some(&mut self.tuning[usize::from(id - 100)]), None),
            _ => return ParamWrite::Ignored,
        };
        if let Some(t) = target_f {
            *t = f;
        }
        if let Some(t) = target_u {
            *t = u;
        }
        match id {
            10 | 11 | 15 | 16 | 23..=25 | 28..=30 | 33..=35 | 50..=53 | 60..=62 => ParamWrite::Smoothed,
            100..=110 => ParamWrite::Stored,
            _ => ParamWrite::Structural,
        }
    }
}

/// What a parameter write marks for the next process call (`0x14145B200`:
/// the parameter object's `+154` and `+88` flags).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamWrite {
    /// Structural: `0x14145CD70` rebuilds what differs.
    Structural,
    /// Smoothed: `0x141460920` recomputes coefficients; levels ramp.
    Smoothed,
    /// Stored with no flag (the tuning, ids 100–110).
    Stored,
    /// An id the plug-in does not define (the native returns success and
    /// stores nothing).
    Ignored,
}

/// The copy of the structural parameters the instance was built from
/// (`+428…+491`, written by the init `0x14145C990` and at the end of
/// `0x14145CD70`).
#[derive(Debug, Clone, PartialEq)]
struct Built {
    er_pattern: u32,
    reverb_delay_ms: f32,
    room_size: f32,
    er_front_back_delay_ms: f32,
    density: f32,
    room_shape: f32,
    reverb_units: u32,
    filter_routing: [[u32; 2]; 3],
    enable_tone: bool,
    enable_er: bool,
}

impl Built {
    fn of(p: &RoomVerbParams) -> Self {
        Built {
            er_pattern: p.er_pattern,
            reverb_delay_ms: p.reverb_delay_ms,
            room_size: p.room_size,
            er_front_back_delay_ms: p.er_front_back_delay_ms,
            density: p.density,
            room_shape: p.room_shape,
            reverb_units: p.reverb_units,
            filter_routing: p.filter_routing,
            enable_tone: p.enable_tone,
            enable_er: p.enable_er,
        }
    }
}

/// The smoothed parameters as the last process call left them (`+344…`,
/// copied from the parameter object at the init and at the end of every
/// process call, `0x14145C720`), which `0x141460920` compares against.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Smoothed {
    decay_s: f32,
    hf_damping: f32,
    diffusion: f32,
    filters: [[f32; 3]; 3],
}

impl Smoothed {
    fn of(p: &RoomVerbParams) -> Self {
        Smoothed { decay_s: p.decay_s, hf_damping: p.hf_damping, diffusion: p.diffusion, filters: p.filters }
    }
}

/// The LCG the plug-in randomizes its delays with.
#[inline]
fn lcg(seed: u32) -> u32 {
    seed.wrapping_mul(196_314_165).wrapping_add(907_633_515)
}

/// `0x14145C090`: milliseconds to distinct odd prime-ish lengths.
fn primes(ms: &[f32], rate: u32) -> Vec<u32> {
    let rate_f = rate as f32;
    let mut out: Vec<i32> = Vec::with_capacity(ms.len());
    for (i, &m) in ms.iter().enumerate() {
        let mut v = ((m * 0.001) * rate_f) as i32;
        if v & 1 == 0 {
            v += 1;
        }
        let bound = f64::from(v).sqrt() as i32 + 1;
        let previous = if i > 0 { out.last().copied() } else { None };
        loop {
            'search: loop {
                if bound <= 3 {
                    break;
                }
                let mut d = 3;
                while v % d != 0 {
                    d += 2;
                    if d >= bound {
                        break 'search;
                    }
                }
                v += 2;
            }
            match previous {
                Some(p) if v == p => v += 2,
                Some(_) => break,
                None if v == 0 => v = 2,
                None => break,
            }
        }
        out.push(v);
    }
    out.into_iter().map(|v| v.max(0) as u32).collect()
}

/// A plain delay line (`0x141462770`: at least four samples).
#[derive(Debug, Clone)]
struct Delay {
    buffer: Vec<f32>,
    pos: usize,
}

impl Delay {
    fn new(samples: u32) -> Self {
        Delay { buffer: vec![0.0; (samples.max(4)) as usize], pos: 0 }
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let len = self.buffer.len();
        let slot = &mut self.buffer[self.pos];
        let out = *slot;
        *slot = x;
        self.pos += 1;
        if self.pos == len {
            self.pos = 0;
        }
        out
    }

    /// `0x1414628A0` in place.
    fn run(&mut self, buf: &mut [f32]) {
        for v in buf {
            *v = self.tick(*v);
        }
    }

    fn clear(&mut self) {
        self.buffer.fill(0.0);
    }
}

/// One tone filter instance: its position and the biquad with the block
/// matrices `0x14140C990` builds.
#[derive(Debug, Clone)]
struct ToneFilter {
    /// Which of the three filters it is (the coefficient recompute
    /// `0x14145C200`/`C350`/`C4A0` designs every instance of one filter).
    source: usize,
    /// Its curve designed: an unknown curve leaves the native's `a0` zero
    /// and every coefficient NaN (measured: the return is NaN from its
    /// first sample); here it filters nothing instead.
    active: bool,
    position: u32,
    /// b0, b1, b2, p = −a1, q = −a2 (+128…+144).
    c: [f32; 5],
    /// The four-sample block matrices M0…M7 (+0…+112).
    m: [[f32; 4]; 8],
    /// x[n−1], x[n−2], y[n−1], y[n−2] (+160).
    s: [f32; 4],
}

impl ToneFilter {
    fn new(source: usize, position: u32, curve: u32, rate: f32, frequency: f32, gain_db: f32, q: f32) -> Self {
        let mut f = ToneFilter { source, active: false, position, c: [0.0; 5], m: [[0.0; 4]; 8], s: [0.0; 4] };
        f.redesign(curve, rate, frequency, gain_db, q);
        f
    }

    /// `0x1414551C0` → `0x14140C990`: new coefficients and block matrices;
    /// the history (`+160`) is kept.
    fn redesign(&mut self, curve: u32, rate: f32, frequency: f32, gain_db: f32, q: f32) {
        let Some([b0, b1, b2, a1, a2]) = design(curve, rate, frequency, gain_db, q) else {
            self.active = false;
            return;
        };
        let (p, q) = (-a1, -a2);
        let c1 = (b0 * p) + b1;
        let c2 = ((c1 * p) + b2) + (b0 * q);
        let c3 = ((c2 * p) + ((p * q) * b0)) + (b1 * q);
        let d1 = (b1 * p) + b2;
        let d2 = (d1 * p) + (b1 * q);
        let d3 = ((d2 + (b1 * q)) * p) + (b2 * q);
        let e1 = b2 * p;
        let e2 = (e1 * p) + (b2 * q);
        let e3 = (((b2 + b2) * q) + (e1 * p)) * p;
        let pp = p * p;
        let f1 = pp + q;
        let f2 = ((q + q) + pp) * p;
        let f3 = ((((q * 3.0) + pp) * p) * p) + (q * q);
        let pq = p * q;
        let g2 = (pq * p) + (q * q);
        let g3 = (((q + q) * q) + (pq * p)) * p;
        self.m = [[b0; 4], [0.0, 0.0, 0.0, c1], [0.0, 0.0, c1, c2], [0.0, c1, c2, c3], [b1, d1, d2, d3], [b2, e1, e2, e3], [p, f1, f2, f3], [q, pq, g2, g3]];
        self.c = [b0, b1, b2, p, q];
        self.active = true;
    }

    /// `0x1414560D0`: the scalar recurrence.
    fn scalar(&mut self, buf: &mut [f32]) {
        let [b0, b1, b2, p, q] = self.c;
        let [mut x1, mut x2, mut y1, mut y2] = self.s;
        for v in buf {
            let x = *v;
            let y = ((((x * b0) + (x2 * b2)) + (x1 * b1)) + (y2 * q)) + (y1 * p);
            *v = y;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = y;
        }
        self.s = [x1, x2, y1, y2];
    }

    /// The block path the kernels inline: whole four-sample blocks through
    /// the matrices, the remainder through the recurrence (the native's
    /// scratch planes are 16-byte aligned, so there is no head).
    fn run(&mut self, buf: &mut [f32]) {
        if !self.active {
            return;
        }
        let blocks = buf.len() / 4 * 4;
        let (head, tail) = buf.split_at_mut(blocks);
        let m = &self.m;
        for chunk in head.as_chunks_mut::<4>().0 {
            let [s0, s1, s2, s3] = self.s;
            let x = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let mut y = [0.0f32; 4];
            for (k, yk) in y.iter_mut().enumerate() {
                let history = (s1 * m[5][k]) + (s0 * m[4][k]);
                *yk = ((((s3 * m[7][k]) + (m[6][k] * s2)) + (m[1][k] * x[2])) + (history + (x[k] * m[0][k]))) + ((x[1] * m[2][k]) + (x[0] * m[3][k]));
            }
            chunk.copy_from_slice(&y);
            self.s = [x[3], x[2], y[3], y[2]];
        }
        self.scalar(tail);
    }
}

/// `0x1414551C0`: a tone filter's normalized `[b0, b1, b2, a1, a2]` for
/// its curve (0 low shelf, 1 peaking, 2 high shelf, 3 low-pass, 4
/// high-pass, 5 band-pass, 6 notch). The trigonometric calls are taken in
/// double and rounded, as the research harness's math services are. Every
/// curve's coefficients were compared bit for bit with the native
/// instances' (`+128…+144`) in the research harness, curves 3–6 on
/// synthetic blocks at every position and past the `0.45 × rate` limit
/// (`reverb_tests.rs` "tone curves"). An unknown curve has no coefficients
/// here: the native leaves `a0 = 0` and divides by it, so its coefficients
/// are all NaN and so is the whole return from its first nonzero sample
/// (measured with curve 7 on the input); the port filters nothing instead
/// (an inactive [`ToneFilter`]), a deliberate divergence no bank reaches.
fn design(curve: u32, rate: f32, frequency: f32, gain_db: f32, q: f32) -> Option<[f32; 5]> {
    let limit = rate * 0.45;
    let f = if limit < frequency { limit } else { frequency };
    let sin = |w: f32| f64::from(w).sin() as f32;
    let cos = |w: f32| f64::from(w).cos() as f32;
    // The approximate `10^(gain/40)` of curves 0–2.
    let shelf_amplitude = || {
        let g = gain_db * 0.025;
        if g >= -37.0 {
            let i = ((g * 27_866_352.0) + 1_065_353_216.0) as i64 as u32;
            let m = f32::from_bits((i & 0x7F_FFFF) + 0x3F80_0000);
            let e = f32::from_bits(i & 0xFF80_0000);
            ((((m * 0.325_189_77) + 0.020_805_772) * m) + 0.653_043_45) * e
        } else {
            0.0
        }
    };
    let (b0, b1, b2, a0, a1, a2) = match curve {
        0 | 2 => {
            let a = shelf_amplitude();
            let w = (f * std::f32::consts::TAU) / rate;
            let (s, c) = (sin(w), cos(w));
            let root2 = f64::from(a).sqrt() + f64::from(a).sqrt();
            let beta = (f64::from(s * 0.707_106_77) * root2) as f32;
            let (am1, ap1) = (a - 1.0, a + 1.0);
            if curve == 0 {
                let lo = ap1 - (am1 * c);
                let hi = (am1 * c) + ap1;
                let b1 = (am1 - (ap1 * c)) * (a + a);
                let a1 = (am1 * -2.0) - ((ap1 * c) + (ap1 * c));
                ((lo + beta) * a, b1, (lo - beta) * a, hi + beta, a1, hi - beta)
            } else {
                let hi = (am1 * c) + ap1;
                let lo = ap1 - (am1 * c);
                let b1 = (((ap1 * c) + am1) * a) * -2.0;
                let half = am1 - (ap1 * c);
                ((hi + beta) * a, b1, (hi - beta) * a, lo + beta, half + half, lo - beta)
            }
        }
        1 => {
            let w = (f * std::f32::consts::TAU) / rate;
            let c = cos(w);
            let a = shelf_amplitude();
            let alpha = sin(w) * (0.5 / q);
            let up = alpha * a;
            let down = alpha / a;
            (up + 1.0, c * -2.0, 1.0 - up, down + 1.0, c * -2.0, 1.0 - down)
        }
        3 | 4 => {
            let w = (f * std::f32::consts::PI) / rate;
            let t = f64::from(w).tan() as f32;
            let base = if curve == 3 { 1.0 / t } else { t };
            let sq = base * base;
            let root = base * std::f32::consts::SQRT_2;
            let b = 1.0 / ((sq + 1.0) + root);
            let a2 = ((sq + 1.0) - root) * b;
            let b1 = if curve == 3 { b + b } else { b * -2.0 };
            (b, b1, b, 1.0, (1.0 - sq) * b1, a2)
        }
        5 => {
            let w = (f * std::f32::consts::TAU) / rate;
            let alpha = sin(w) * (0.5 / q);
            (alpha, 0.0, -alpha, alpha + 1.0, cos(w) * -2.0, 1.0 - alpha)
        }
        6 => {
            let w = (f * std::f32::consts::TAU) / rate;
            let alpha = sin(w) * (0.5 / q);
            let b1 = cos(w) * -2.0;
            (1.0, b1, 1.0, alpha + 1.0, b1, 1.0 - alpha)
        }
        _ => return None,
    };
    let inv = 1.0 / a0;
    Some([inv * b0, inv * b1, inv * b2, inv * a1, inv * a2])
}

/// The early reflections (`0x141461C40`, `0x141461F40`): a ring the input
/// is written to, read by each tap a multiple of four samples back.
#[derive(Debug, Clone)]
struct EarlyReflections {
    buffer: Vec<f32>,
    write: usize,
    /// `(offset ahead of the write position, gain)` per tap and side.
    taps: [Vec<(usize, f32)>; 2],
}

impl EarlyReflections {
    fn new(pattern: u32, room_size: f32, rate: u32) -> Option<Self> {
        let p = ER_PATTERNS.get(pattern as usize)?;
        let tap = |t: &[u32; 2]| (f32::from_bits(t[0]), f32::from_bits(t[1]));
        let (left, right): (Taps, Taps) = (p.left.iter().map(tap).collect(), p.right.iter().map(tap).collect());
        if left.is_empty() || left.len() > 64 || right.is_empty() || right.len() > 64 {
            return None;
        }
        let scale = 2f64.powf(f64::from(room_size * 0.01)) as f32;
        let rate_f = rate as f32;
        let (l0, r0) = (left.first()?.0, right.first()?.0);
        let first = (if l0 < r0 { l0 } else { r0 }) * scale;
        let (ll, rl) = (left.last()?.0, right.last()?.0);
        let last = if ll > rl { ll } else { rl };
        let mut n = ((((last * scale) - first) * 0.001) * rate_f) as i32 as u32;
        if n < 4 {
            n = 4;
        } else if n > 0xFFFF {
            return None;
        }
        let n = (n & 0xFFFC) as usize;
        let side = |taps: &[(f32, f32)]| {
            let mut out = Vec::new();
            let mut previous: i64 = -1;
            for &(t, g) in taps {
                let at = ((((scale * t) - first) * 0.001) * rate_f) as i32 as i64 & !3;
                let at = if at >= n as i64 { n as i64 - 4 } else { at };
                if at != previous {
                    out.push((if at == 0 { 0 } else { n - at as usize }, g));
                }
                previous = at;
            }
            out
        };
        Some(EarlyReflections { buffer: vec![0.0; n], write: 0, taps: [side(&left), side(&right)] })
    }

    /// `0x1414610F0`'s pre-delay (`0x141460F70`): samples, or 0 for none.
    fn pre_delay(pattern: u32, room_size: f32, rate: u32) -> u32 {
        let Some(p) = ER_PATTERNS.get(pattern as usize) else { return 0 };
        let scale = 2f64.powf(f64::from(room_size * 0.01)) as f32;
        let first = |taps: &[[u32; 2]]| taps.first().map_or(0.0, |t| f32::from_bits(t[0]) * scale);
        let (r, l) = (first(p.right), first(p.left));
        let m = if r < l { r } else { l };
        ((m * rate as f32) * 0.001) as i32 as u32
    }

    fn run(&mut self, input: &[f32], left: &mut [f32], right: &mut [f32]) {
        let n = self.buffer.len();
        for ((&x, l), r) in input.iter().zip(left.iter_mut()).zip(right.iter_mut()) {
            self.buffer[self.write] = x;
            for (side, out) in [(0usize, &mut *l), (1, &mut *r)] {
                let mut acc = 0.0f32;
                for &(offset, g) in &self.taps[side] {
                    acc += self.buffer[(self.write + offset) % n] * g;
                }
                *out = acc;
            }
            self.write += 1;
            if self.write == n {
                self.write = 0;
            }
        }
    }

    fn clear(&mut self) {
        self.buffer.fill(0.0);
    }
}

/// A diffusion all-pass (`0x1414623D0`, `0x141462440`).
#[derive(Debug, Clone)]
struct Allpass {
    /// Pairs: the delayed input and output.
    buffer: Vec<[f32; 2]>,
    pos: usize,
    g: f32,
}

impl Allpass {
    fn run(&mut self, buf: &mut [f32]) {
        let len = self.buffer.len();
        for v in buf {
            let x = *v;
            let slot = &mut self.buffer[self.pos];
            let old = slot[0];
            slot[0] = x;
            let y = ((x - slot[1]) * self.g) + old;
            slot[1] = y;
            *v = y;
            self.pos += 1;
            if self.pos == len {
                self.pos = 0;
            }
        }
    }
}

/// One reverb unit (`0x141462B90`, kernel `0x141463710`): four damped
/// lines with a −½ Householder feedback and a rotation, and its input delay.
#[derive(Debug, Clone)]
struct Unit {
    /// The four line lengths, samples (`0x14145C090`'s values; the damping
    /// recompute `0x141462980` reads them).
    lengths: [u32; 4],
    lines: [Vec<f32>; 4],
    pos: [usize; 4],
    alpha: [f32; 4],
    beta: [f32; 4],
    y: [f32; 4],
    input: Delay,
}

impl Unit {
    /// Add the unit's response to `x` into `out` (`0x141463710`).
    fn run(&mut self, x: &[f32], out: &mut [f32]) {
        let (a, b) = (self.alpha, self.beta);
        let mut i = 0;
        let total = x.len().min(out.len());
        while i < total {
            let mut span = total - i;
            for (line, &p) in self.lines.iter().zip(self.pos.iter()) {
                span = span.min(line.len() - p);
            }
            let blocks = span / 4;
            for _ in 0..blocks {
                // Four time steps at once, read before written.
                let mut d = [[0.0f32; 4]; 4];
                for (t, dt) in d.iter_mut().enumerate() {
                    for (l, v) in dt.iter_mut().enumerate() {
                        *v = self.lines[l][self.pos[l] + t];
                    }
                }
                let mut ys = [[0.0f32; 4]; 4];
                let mut prev = self.y;
                for (t, yt) in ys.iter_mut().enumerate() {
                    for l in 0..4 {
                        yt[l] = (d[t][l] * a[l]) + (prev[l] * b[l]);
                    }
                    prev = *yt;
                }
                self.y = prev;
                for (t, yt) in ys.iter().enumerate() {
                    let o = &mut out[i + t];
                    *o = ((yt[0] + yt[2]) + *o) - (yt[1] + yt[3]);
                    let s = ((((yt[0] + yt[1]) + yt[2]) + yt[3]) * -0.5) + x[i + t];
                    for l in 0..4 {
                        self.lines[l][self.pos[l] + t] = s + yt[(l + 1) % 4];
                    }
                }
                for p in &mut self.pos {
                    *p += 4;
                }
                i += 4;
            }
            for _ in 0..span % 4 {
                let mut y = [0.0f32; 4];
                for l in 0..4 {
                    y[l] = (self.lines[l][self.pos[l]] * a[l]) + (b[l] * self.y[l]);
                }
                self.y = y;
                let o = &mut out[i];
                *o += (y[0] + y[2]) + (-y[1] + -y[3]);
                let h = [y[0] * -0.5, y[1] * -0.5, y[2] * -0.5, y[3] * -0.5];
                let s = (h[0] + h[2]) + (h[1] + h[3]);
                for l in 0..4 {
                    self.lines[l][self.pos[l]] = (y[(l + 1) % 4] + s) + x[i];
                    self.pos[l] += 1;
                }
                i += 1;
            }
            for (line, p) in self.lines.iter().zip(self.pos.iter_mut()) {
                if *p == line.len() {
                    *p = 0;
                }
            }
            if span == 0 {
                break;
            }
        }
    }

    /// The surround kernels' unit (`0x141462CD0`): the same network, its
    /// response added into three outputs: `o[0]` with signs `+ − + −`
    /// (as [`Self::run`]), `o[1]` with `+ + − −` and `o[2]` with
    /// `+ − − +` over the four lines.
    fn run3(&mut self, x: &[f32], o: [&mut [f32]; 3]) {
        let [o0, o1, o2] = o;
        let (a, b) = (self.alpha, self.beta);
        let mut i = 0;
        let total = x.len().min(o0.len()).min(o1.len()).min(o2.len());
        while i < total {
            let mut span = total - i;
            for (line, &p) in self.lines.iter().zip(self.pos.iter()) {
                span = span.min(line.len() - p);
            }
            let blocks = span / 4;
            for _ in 0..blocks {
                let mut d = [[0.0f32; 4]; 4];
                for (t, dt) in d.iter_mut().enumerate() {
                    for (l, v) in dt.iter_mut().enumerate() {
                        *v = self.lines[l][self.pos[l] + t];
                    }
                }
                let mut ys = [[0.0f32; 4]; 4];
                let mut prev = self.y;
                for (t, yt) in ys.iter_mut().enumerate() {
                    for l in 0..4 {
                        yt[l] = (d[t][l] * a[l]) + (prev[l] * b[l]);
                    }
                    prev = *yt;
                }
                self.y = prev;
                for (t, yt) in ys.iter().enumerate() {
                    let k = i + t;
                    o0[k] = ((yt[0] + yt[2]) + o0[k]) - (yt[1] + yt[3]);
                    o1[k] = (o1[k] + (yt[0] + yt[1])) - (yt[2] + yt[3]);
                    o2[k] = ((yt[0] + yt[3]) + o2[k]) - (yt[1] + yt[2]);
                    let s = ((((yt[0] + yt[1]) + yt[2]) + yt[3]) * -0.5) + x[k];
                    for l in 0..4 {
                        self.lines[l][self.pos[l] + t] = s + yt[(l + 1) % 4];
                    }
                }
                for p in &mut self.pos {
                    *p += 4;
                }
                i += 4;
            }
            for _ in 0..span % 4 {
                let mut y = [0.0f32; 4];
                for l in 0..4 {
                    y[l] = (self.lines[l][self.pos[l]] * a[l]) + (b[l] * self.y[l]);
                }
                self.y = y;
                o0[i] += (y[0] + y[2]) + (-y[1] + -y[3]);
                o1[i] += (y[0] + -y[2]) + (y[1] + -y[3]);
                o2[i] += (y[0] + -y[2]) + (-y[1] + y[3]);
                let h = [y[0] * -0.5, y[1] * -0.5, y[2] * -0.5, y[3] * -0.5];
                let s = (h[0] + h[2]) + (h[1] + h[3]);
                for l in 0..4 {
                    self.lines[l][self.pos[l]] = (y[(l + 1) % 4] + s) + x[i];
                    self.pos[l] += 1;
                }
                i += 1;
            }
            for (line, p) in self.lines.iter().zip(self.pos.iter_mut()) {
                if *p == line.len() {
                    *p = 0;
                }
            }
            if span == 0 {
                break;
            }
        }
    }

    fn clear(&mut self) {
        for line in &mut self.lines {
            line.fill(0.0);
        }
        self.y = [0.0; 4];
        self.input.clear();
    }

    /// `0x141462980`: the damping (`0x141462AF0`, the longest line) and the
    /// four lines' filters (`0x141462A30`) for a new decay or HF damping;
    /// the lines and their history are kept.
    fn retune(&mut self, decay: f32, hf: f32, rate: u32) {
        let damping = unit_damping(self.lengths[3], decay, hf, rate);
        for i in 0..4 {
            (self.alpha[i], self.beta[i]) = line_filter(self.lengths[i], decay, damping, rate);
        }
    }
}

/// `0x1414611F0`: the reverb units and the DC filters' input scale
/// (`(1/√units) × √2`). `None` with no unit [inferred: the native's
/// allocation of zero units is not traced; `RoomVerb::new` has always
/// refused it].
fn build_units(params: &RoomVerbParams, rate: u32) -> Option<(Vec<Unit>, f32)> {
    let rate_f = rate as f32;
    let t = &params.tuning;
    let units_n = params.reverb_units as usize;
    if units_n == 0 {
        return None;
    }
    let spread = unit_spread(4 * units_n, params.density, params.room_shape, t);
    let lengths = primes(&spread, rate);
    let rnd = (t[10] * 2.328_306_4e-12) * (t[9] / units_n as f32);
    let base = t[9] / units_n as f32;
    let mut seed: u32 = 29_101_977;
    let mut units = Vec::with_capacity(units_n);
    for k in 0..units_n {
        seed = lcg(seed);
        let ms = ((seed as f32) * rnd) + base;
        let input = ((ms * 0.001) * rate_f) as i64 as u32;
        let ls = [*lengths.get(k)?, *lengths.get(k + units_n)?, *lengths.get(k + 2 * units_n)?, *lengths.get(k + 3 * units_n)?];
        let mut unit = Unit { lengths: ls, lines: ls.map(|l| vec![0.0; l.max(4) as usize]), pos: [0; 4], alpha: [0.0; 4], beta: [0.0; 4], y: [0.0; 4], input: Delay::new(input) };
        unit.retune(params.decay_s, params.hf_damping, rate);
        units.push(unit);
    }
    let dc_gain = if units_n > 1 { (1.0 / (units_n as f32 as f64).sqrt()) as f32 } else { 1.0 } * std::f32::consts::SQRT_2;
    Some((units, dc_gain))
}

/// `0x1414615A0`: the tone filter instances in filter order; position 1
/// has one per early-reflection side, and only while the reflections run.
fn build_filters(params: &RoomVerbParams, rate: u32, er_on: bool) -> Vec<ToneFilter> {
    let mut filters = Vec::new();
    if params.enable_tone {
        for (i, &[position, curve]) in params.filter_routing.iter().enumerate() {
            let [gain, frequency, q] = params.filters[i];
            let count = match position {
                1 if er_on => 2,
                2 | 3 => 1,
                _ => 0,
            };
            for _ in 0..count {
                filters.push(ToneFilter::new(i, position, curve, rate as f32, frequency, gain, q));
            }
        }
    }
    filters
}

/// `0x141460F70`, `0x1414610F0`: the early reflections' pre-delay and taps.
/// `None` when the native would fail (a pattern past the table, a buffer
/// past 65,535 samples).
fn build_er(params: &RoomVerbParams, rate: u32) -> Option<(Option<Delay>, EarlyReflections)> {
    let pre = EarlyReflections::pre_delay(params.er_pattern, params.room_size, rate);
    Some((if pre != 0 { Some(Delay::new(pre)) } else { None }, EarlyReflections::new(params.er_pattern, params.room_size, rate)?))
}

/// `0x141461040`: the rear channels' early-reflection delay (the
/// front-back delay, one per rear channel, when the layout has them).
fn build_er_rear(params: &RoomVerbParams, rate: u32, layout: ReturnLayout, er_on: bool) -> Option<[Delay; 2]> {
    let back = ((params.er_front_back_delay_ms * 0.001) * rate as f32) as i32 as u32;
    (er_on && back != 0 && layout.mask() & 0x30 == 0x30).then(|| [Delay::new(back), Delay::new(back)])
}

/// `0x141461550`: the reverb pre-delay.
fn build_reverb_delay(params: &RoomVerbParams, rate: u32) -> Option<Delay> {
    let pre = ((params.reverb_delay_ms * 0.001) * rate as f32) as i64 as u32;
    (pre != 0).then(|| Delay::new(pre))
}

/// The diffusion all-pass `j`'s gain (`0x141460920`: `max(d × .0247212 −
/// (3 − j) × .61803, 0)`, at most `.61803`; its constants `0x141E9AC60`
/// and `0x141E9AC5C` are `3 ×` and `2 ×` the step in single precision).
fn diffusion_gain(diffusion: f32, j: usize) -> f32 {
    let mut g = (diffusion * 0.024_721_2) - ((3 - j as i32) as f32 * DIFFUSION_STEP);
    g = if g > 0.0 { g } else { 0.0 };
    if g >= DIFFUSION_STEP { DIFFUSION_STEP } else { g }
}

/// `0x141462AF0`: the damping ratio the longest line limits.
fn unit_damping(longest: u32, decay: f32, hf: f32, rate: u32) -> f32 {
    let mut k = 1.0 - f64::from(hf) * f64::from(hf);
    let x = 10f64.powf((f64::from(longest) * -3.0) / (f64::from(decay) * f64::from(rate)));
    let q = x.log10() * 0.575_646_273_248_511_6;
    if q * k > 1.0 {
        k = 1.0 / q;
    }
    (1.0 - k).sqrt() as f32
}

/// `0x141462A30`: one line's `(alpha, beta)`.
fn line_filter(length: u32, decay: f32, damping: f32, rate: u32) -> (f32, f32) {
    let x = 10f64.powf((f64::from(length) * -3.0) / (f64::from(decay) * f64::from(rate)));
    let k = 1.0 - f64::from(damping) * f64::from(damping);
    let v = (x.log10() * 0.575_646_273_248_511_6) * k;
    let v = if v < 0.999 { v } else { 0.999 };
    (((1.0 - v) * x) as f32, -((-v) as f32))
}

/// The DC filter (`0x141462640`): `y = (g x − g x[n−1]) + R y[n−1]`.
#[derive(Debug, Clone, Copy, Default)]
struct DcFilter {
    x: f32,
    y: f32,
}

impl DcFilter {
    fn run(&mut self, buf: &mut [f32], gain: f32, r: f32) {
        for v in buf {
            let xs = gain * *v;
            let y = (xs - self.x) + (self.y * r);
            self.x = xs;
            self.y = y;
            *v = y;
        }
    }
}

/// `0x141456D90`: `out = (A·l + dry·out) + B·r`, constant or ramped from
/// the previous gains over the span.
fn mix(out: &mut [f32], l: &[f32], r: &[f32], dry: [f32; 2], a: [f32; 2], b: [f32; 2]) {
    if dry[0] == dry[1] && a[0] == a[1] && b[0] == b[1] {
        for ((o, &lv), &rv) in out.iter_mut().zip(l).zip(r) {
            *o = ((lv * a[1]) + (*o * dry[1])) + (rv * b[1]);
        }
        return;
    }
    let inv = 1.0 / out.len() as f32;
    let steps = [(dry[1] - dry[0]) * inv, (a[1] - a[0]) * inv, (b[1] - b[0]) * inv];
    let (mut d, mut ga, mut gb) = (dry[0], a[0], b[0]);
    for ((o, &lv), &rv) in out.iter_mut().zip(l).zip(r) {
        *o = ((ga * lv) + (d * *o)) + (gb * rv);
        d += steps[0];
        ga += steps[1];
        gb += steps[2];
    }
}

/// The width's two output gains (`g`, `h`): `g = w × 0.0016271889 +
/// 0.707106`, `h = √(1 − g²)` (0 when not positive).
fn width_gains(w: f32) -> (f32, f32) {
    let g = (w * 0.001_627_188_9) + CENTER;
    let t = 1.0 - (g * g);
    (g, if t > 0.0 { t.sqrt() } else { 0.0 })
}

/// `0x141463C40`: sum the input planes of `mask` (pipeline order, LFE
/// last) into `out` at `sqrt(1 / (full + c² + l²))`, the center plane
/// times `c` and the LFE plane times `l` (each input level limited to 1).
fn downmix(planes: &[f32], frames: usize, at: usize, mask: u32, center: f32, lfe: f32, out: &mut [f32]) {
    let c = if center < 1.0 { center } else { 1.0 };
    let l = if lfe < 1.0 { lfe } else { 1.0 };
    let mut full = 0.0f32;
    for bit in [0x1, 0x2, 0x200, 0x400, 0x10, 0x20] {
        if mask & bit != 0 {
            full += 1.0;
        }
    }
    let cc = if mask & 4 != 0 { c * c } else { 0.0 };
    let ll = if mask & 8 != 0 { l * l } else { 0.0 };
    let g = (1.0 / ((cc + full) + ll)).sqrt();
    out.fill(0.0);
    // Channels by ascending bit, the LFE once it is the only one left.
    let mut remaining = mask;
    let mut bit = 1u32;
    let mut plane = 0usize;
    while remaining != 0 && bit != 0 {
        if remaining & bit != 0 || remaining == 8 {
            let gain = if remaining == 8 {
                g * l
            } else if bit & 8 != 0 {
                bit <<= 1;
                continue;
            } else if bit & 4 != 0 {
                g * c
            } else {
                g
            };
            let src = &planes[plane * frames + at..plane * frames + at + out.len()];
            for (o, &x) in out.iter_mut().zip(src) {
                *o += x * gain;
            }
            remaining &= if remaining == 8 { !8 } else { !bit };
            plane += 1;
        }
        bit <<= 1;
    }
}

/// A running RoomVerb instance (masks 3 and 4, `0x3F` and `0x63F`).
#[derive(Debug, Clone)]
pub struct RoomVerb {
    layout: ReturnLayout,
    rate: u32,
    /// On an auxiliary bus: the dry level is zeroed at the init and on
    /// every smoothed update (`0x14145C9F1`, `0x141460920`).
    aux: bool,
    /// The parameter object as written (`0x14145B8A0`, `0x14145B200`).
    params: RoomVerbParams,
    /// Its two flags: structural (+154) and smoothed (+88).
    structural_dirty: bool,
    smoothed_dirty: bool,
    /// What the structure was built from (`+428…`) and the smoothed values
    /// the last call left (`+344…`).
    built: Built,
    smoothed_prev: Smoothed,
    /// The early reflections run (`+300`: the parameter's switch, from the
    /// init and on its change).
    er_on: bool,
    /// Linear levels (+412 dry, +416 early, +420 late), previous and now.
    levels: [f32; 3],
    levels_prev: [f32; 3],
    /// The surround kernels' speaker levels (+396 front, +400 rear, +404
    /// center, +408 LFE), previous and now.
    speakers: [f32; 4],
    speakers_prev: [f32; 4],
    /// The input LFE level (+124; the downmix limits it to 1).
    input_lfe: f32,
    /// The rear early reflections' extra delay (`0x141461040`: the front-back
    /// delay, one per rear channel, when the layout has them).
    er_rear: Option<[Delay; 2]>,
    width: f32,
    width_prev: f32,
    input_center: f32,
    filters: Vec<ToneFilter>,
    reverb_delay: Option<Delay>,
    er_delay: Option<Delay>,
    er: Option<EarlyReflections>,
    diffusers: Vec<Allpass>,
    units: Vec<Unit>,
    /// `(1/√units) × √2` and the DC coefficient.
    dc_gain: f32,
    dc_r: f32,
    /// One DC filter per late plane: front left and right, then (surround)
    /// the center pair and the rear pair.
    dc: [DcFilter; 6],
    scratch: Box<[[f32; CHUNK]; 12]>,
}

impl RoomVerb {
    /// An instance for `params` at `rate` on `layout`; `aux`: on an
    /// auxiliary bus, whose context zeroes the dry level at
    /// initialization (`0x14145C9F1`, wwise-dsp.md §2). `None` when the
    /// native initialization would fail (an early-reflection buffer past
    /// 65,535 samples, a pattern past the table) or no reverb unit exists.
    pub fn new(params: &RoomVerbParams, rate: u32, layout: ReturnLayout, aux: bool) -> Option<Self> {
        let rate_f = rate as f32;
        let t = &params.tuning;
        let er_on = params.enable_er;
        // Tone filters (`0x1414615A0`, `0x14145C200`…).
        let filters = build_filters(params, rate, er_on);
        // Reverb units (`0x1414611F0`).
        let (units, dc_gain) = build_units(params, rate)?;
        // Early reflections (`0x141460F70`, `0x1414610F0`).
        let (er_delay, er) = if er_on {
            let (pre, er) = build_er(params, rate)?;
            (pre, Some(er))
        } else {
            (None, None)
        };
        // Reverb pre-delay (`0x141461550`).
        let reverb_delay = build_reverb_delay(params, rate);
        // Diffusion (`0x14145BBD0`, `0x14145C090`, `0x1414623D0`).
        let diffusion = diffusion_delays(t);
        let diffusers = primes(&diffusion, rate).into_iter().enumerate().map(|(j, l)| Allpass { buffer: vec![[0.0; 2]; l.max(1) as usize], pos: 0, g: diffusion_gain(params.diffusion, j) }).collect();
        let dc_r = 1.0 - ((std::f32::consts::TAU / rate_f) * t[8]);
        let er_rear = build_er_rear(params, rate, layout, er_on);
        let mut verb = RoomVerb {
            layout,
            rate,
            aux,
            params: params.clone(),
            structural_dirty: false,
            smoothed_dirty: false,
            built: Built::of(params),
            smoothed_prev: Smoothed::of(params),
            er_on,
            levels: [0.0; 3],
            levels_prev: [0.0; 3],
            speakers: [0.0; 4],
            speakers_prev: [0.0; 4],
            input_lfe: 0.0,
            er_rear,
            width: 0.0,
            width_prev: params.stereo_width,
            input_center: 0.0,
            filters,
            reverb_delay,
            er_delay,
            er,
            diffusers,
            units,
            dc_gain,
            dc_r,
            dc: [DcFilter::default(); 6],
            scratch: Box::new([[0.0; CHUNK]; 12]),
        };
        verb.load_levels();
        verb.levels_prev = verb.levels;
        verb.speakers_prev = verb.speakers;
        Some(verb)
    }

    /// Each tone filter instance's position and coefficient bits
    /// `[b0, b1, b2, −a1, −a2]` (the native's `+176` and `+128…+144`),
    /// zeros for an inactive one.
    #[cfg(test)]
    pub(super) fn tone_coefficients(&self) -> Vec<(u32, [u32; 5])> {
        self.filters.iter().map(|f| (f.position, if f.active { f.c.map(f32::to_bits) } else { [0; 5] })).collect()
    }

    /// The parameter object as last written.
    pub fn params(&self) -> &RoomVerbParams {
        &self.params
    }

    /// Write one parameter by id (`0x14145B200`, see
    /// [`RoomVerbParams::set_param`]); the next [`Self::process`] call acts
    /// on it as the native's does (module table). This is the path an
    /// effect RTPC takes.
    pub fn set_param(&mut self, id: u16, value: [u8; 4]) -> ParamWrite {
        let write = self.params.set_param(id, value);
        match write {
            ParamWrite::Structural => self.structural_dirty = true,
            ParamWrite::Smoothed => self.smoothed_dirty = true,
            ParamWrite::Stored | ParamWrite::Ignored => {}
        }
        self.load_levels();
        write
    }

    /// Load a whole block (`0x14145B8A0`): every value replaced and both
    /// flags set, so the next process call rebuilds what differs from the
    /// built structure, recomputes what differs from the last call's
    /// smoothed values, and ramps the levels; nothing that did not change
    /// loses its history.
    pub fn set_params(&mut self, params: &RoomVerbParams) {
        self.params = params.clone();
        self.structural_dirty = true;
        self.smoothed_dirty = true;
        self.load_levels();
    }

    /// The parameter object's amplitudes and width as the kernels read them
    /// (the loader and `0x14145B200` convert at the write; the dry level of
    /// an auxiliary instance reads zero, since `0x141460920` zeroes it
    /// before any kernel runs after a write).
    fn load_levels(&mut self) {
        let p = &self.params;
        let dry = if self.aux { 0.0 } else { db_to_amplitude(p.dry_db) };
        self.levels = [dry, db_to_amplitude(p.er_db), p.reverb_amplitude()];
        self.speakers = [p.front_db, p.rear_db, p.center_db, p.lfe_db].map(db_to_amplitude);
        self.width = p.stereo_width;
        self.input_center = db_to_amplitude(p.input_center_db);
        self.input_lfe = db_to_amplitude(p.input_lfe_db);
    }

    /// `0x14145CD70`: rebuild what the structural parameters changed, in
    /// the native's order, each new piece cleared (`0x141462960`,
    /// `0x141460C40`, `0x141460CC0`, `0x1414623B0`). `false` when a
    /// rebuild fails: the call renders nothing and the flag stays set, so
    /// the next call tries again from the same built copy.
    fn apply_structural(&mut self) -> bool {
        let p = self.params.clone();
        let b = self.built.clone();
        let rate = self.rate;
        // The units (`0x1414618C0`, `0x1414611F0`, `0x141460C40`); the DC
        // filters keep their state.
        if b.reverb_units != p.reverb_units || p.room_shape != b.room_shape || p.density != b.density {
            self.units.clear();
            let Some((units, dc_gain)) = build_units(&p, rate) else { return false };
            self.units = units;
            self.dc_gain = dc_gain;
        }
        let tone_any = p.enable_tone && p.filter_routing.iter().any(|r| r[0] != 0);
        // The early reflections switched: the rear delays, the pre-delay
        // and the reflections freed and rebuilt; the tone filters too
        // (position 1 has instances only while the reflections run).
        if p.enable_er != b.enable_er {
            self.er_rear = None;
            self.er_delay = None;
            self.er = None;
            self.er_on = p.enable_er;
            self.er_rear = build_er_rear(&p, rate, self.layout, self.er_on);
            if self.er_on {
                let Some((pre, er)) = build_er(&p, rate) else { return false };
                self.er_delay = pre;
                self.er = Some(er);
            }
            if tone_any {
                self.filters = build_filters(&p, rate, self.er_on);
            }
        }
        // The front-back delay (`0x141461040`).
        if p.er_front_back_delay_ms != b.er_front_back_delay_ms {
            self.er_rear = build_er_rear(&p, rate, self.layout, self.er_on);
        }
        // The reverb pre-delay (`0x141461550`).
        if p.reverb_delay_ms != b.reverb_delay_ms {
            self.reverb_delay = build_reverb_delay(&p, rate);
        }
        // The pattern or room size: the reflections and their pre-delay.
        if b.er_pattern != p.er_pattern || p.room_size != b.room_size {
            self.er_delay = None;
            self.er = None;
            if self.er_on {
                let Some((pre, er)) = build_er(&p, rate) else { return false };
                self.er_delay = pre;
                self.er = Some(er);
            }
        }
        // Tone on/off or a position (`0x141461960`, `0x1414615A0`,
        // `0x141460CC0`); turned off, the instances stay and do not run.
        let positions = |r: &[[u32; 2]; 3]| [r[0][0], r[1][0], r[2][0]];
        if (b.enable_tone != p.enable_tone || positions(&b.filter_routing) != positions(&p.filter_routing)) && tone_any {
            self.filters = build_filters(&p, rate, self.er_on);
        }
        // A curve: that filter's coefficients only.
        for i in 0..3 {
            if b.filter_routing[i][1] != p.filter_routing[i][1] {
                self.redesign_filter(i);
            }
        }
        self.built = Built::of(&p);
        self.structural_dirty = false;
        true
    }

    /// `0x14145C200` / `0x14145C350` / `0x14145C4A0`: filter `i`'s instances
    /// redesigned from the parameter object (only while tone runs, its
    /// position is set, and a position-1 filter has reflections); their
    /// histories kept.
    fn redesign_filter(&mut self, i: usize) {
        let p = &self.params;
        let [position, curve] = p.filter_routing[i];
        if !p.enable_tone || position == 0 || (position == 1 && !self.er_on) {
            return;
        }
        let [gain, frequency, q] = p.filters[i];
        for f in self.filters.iter_mut().filter(|f| f.source == i) {
            f.position = position;
            f.redesign(curve, self.rate as f32, frequency, gain, q);
        }
    }

    /// `0x141460920`: what the smoothed parameters changed since the last
    /// call: the units' line filters (decay, HF damping), the all-pass gains
    /// (diffusion), a tone filter's coefficients (its gain, frequency, Q).
    /// Histories are kept. The levels need nothing here: the mix ramps them.
    fn apply_smoothed(&mut self) {
        let p = self.params.clone();
        let prev = self.smoothed_prev;
        if prev.decay_s != p.decay_s || prev.hf_damping != p.hf_damping {
            for u in &mut self.units {
                u.retune(p.decay_s, p.hf_damping, self.rate);
            }
        }
        if p.diffusion != prev.diffusion {
            for (j, a) in self.diffusers.iter_mut().enumerate() {
                a.g = diffusion_gain(p.diffusion, j);
            }
        }
        for i in 0..3 {
            if prev.filters[i] != p.filters[i] {
                self.redesign_filter(i);
            }
        }
        self.smoothed_dirty = false;
    }

    /// The start of `0x14145C720`: the flags, then the kernels. `false`:
    /// a rebuild failed and this call renders nothing.
    fn begin_call(&mut self) -> bool {
        if self.structural_dirty && !self.apply_structural() {
            return false;
        }
        if self.smoothed_dirty {
            self.apply_smoothed();
        }
        true
    }

    pub fn layout(&self) -> ReturnLayout {
        self.layout
    }

    /// Clear every history (`0x141460B50`); positions are kept.
    pub fn reset(&mut self) {
        for d in [self.reverb_delay.as_mut(), self.er_delay.as_mut()].into_iter().flatten() {
            d.clear();
        }
        if let Some(er) = self.er.as_mut() {
            er.clear();
        }
        for d in self.er_rear.iter_mut().flatten() {
            d.clear();
        }
        self.dc = [DcFilter::default(); 6];
        for f in &mut self.filters {
            f.s = [0.0; 4];
        }
        for u in &mut self.units {
            u.clear();
        }
        for a in &mut self.diffusers {
            a.buffer.fill([0.0; 2]);
        }
    }

    /// Process one call of `frames` frames in place: `planes` holds the
    /// layout's planes one after another, each `frames` long. The native
    /// works in 256-frame chunks and four-sample groups; `frames` should be
    /// a multiple of four.
    ///
    /// Parameter writes since the last call take effect here, as the
    /// native's process call applies them (module doc). A rebuild that
    /// fails leaves `planes` unchanged.
    pub fn process(&mut self, planes: &mut [f32], frames: usize) {
        let channels = self.layout.channels();
        if frames == 0 || planes.len() < frames * channels {
            return;
        }
        if !self.begin_call() {
            return;
        }
        if matches!(self.layout, ReturnLayout::Surround51 | ReturnLayout::Surround71) {
            self.process_surround(planes, frames);
        } else {
            self.process_two(planes, frames);
        }
        // `0x14145C720`'s end: the smoothed values this call left.
        self.smoothed_prev = Smoothed::of(&self.params);
    }

    /// The mono and stereo kernel (`0x14145D270`).
    fn process_two(&mut self, planes: &mut [f32], frames: usize) {
        let tone = self.params.enable_tone;
        let mut done = 0;
        while done < frames {
            let n = (frames - done).min(CHUNK);
            let [input, late_in, late_l, late_r, er_l, er_r, ..] = &mut *self.scratch;
            let (input, late_in, late_l, late_r) = (&mut input[..n], &mut late_in[..n], &mut late_l[..n], &mut late_r[..n]);
            let (er_l, er_r) = (&mut er_l[..n], &mut er_r[..n]);
            // `0x141463C40`: the downmix.
            match self.layout {
                ReturnLayout::Mono => {
                    let c = if self.input_center < 1.0 { self.input_center } else { 1.0 };
                    let gain = (1.0 / ((c * c) + 0.0)).sqrt() * c;
                    for (v, &x) in input.iter_mut().zip(&planes[done..done + n]) {
                        *v = (x * gain) + 0.0;
                    }
                }
                ReturnLayout::Stereo => {
                    let gain = (1.0f32 / 2.0).sqrt();
                    for (i, v) in input.iter_mut().enumerate() {
                        let l = (planes[done + i] * gain) + 0.0;
                        *v = (planes[frames + done + i] * gain) + l;
                    }
                }
                ReturnLayout::Surround51 | ReturnLayout::Surround71 => {}
            }
            for f in self.filters.iter_mut().filter(|f| tone && f.position == 3) {
                f.run(input);
            }
            match self.reverb_delay.as_mut() {
                Some(d) => {
                    for (o, &x) in late_in.iter_mut().zip(input.iter()) {
                        *o = d.tick(x);
                    }
                }
                None => late_in.copy_from_slice(input),
            }
            if let Some(d) = self.er_delay.as_mut() {
                d.run(input);
            }
            if let Some(er) = self.er.as_mut() {
                er.run(input, er_l, er_r);
                let mut pending = self.filters.iter_mut().filter(|f| tone && f.position == 1);
                while let (Some(fl), Some(fr)) = (pending.next(), pending.next()) {
                    fl.run(er_l);
                    fr.run(er_r);
                }
            }
            for a in &mut self.diffusers {
                a.run(late_in);
            }
            for f in self.filters.iter_mut().filter(|f| tone && f.position == 2) {
                f.run(late_in);
            }
            late_l.fill(0.0);
            late_r.fill(0.0);
            for (j, u) in self.units.iter_mut().enumerate() {
                u.input.run(late_in);
                u.run(late_in, if j & 1 == 0 { &mut *late_l } else { &mut *late_r });
            }
            self.dc[0].run(late_l, self.dc_gain, self.dc_r);
            self.dc[1].run(late_r, self.dc_gain, self.dc_r);
            let [dry, er_level, late] = self.levels;
            let [dry_prev, er_prev, late_prev] = self.levels_prev;
            let (g_prev, h_prev) = width_gains(self.width_prev);
            let (g, h) = width_gains(self.width);
            match self.layout {
                ReturnLayout::Mono => {
                    let out = &mut planes[done..done + n];
                    mix(out, late_l, late_r, [dry_prev, dry], [late_prev * CENTER, late * CENTER], [late_prev * CENTER, late * CENTER]);
                    if self.er.is_some() {
                        mix(out, er_l, er_r, [1.0, 1.0], [er_prev * CENTER, er_level * CENTER], [er_prev * CENTER, er_level * CENTER]);
                    }
                }
                ReturnLayout::Stereo => {
                    let (left, right) = planes.split_at_mut(frames);
                    for (out, (a, b)) in [(&mut left[done..done + n], ((g_prev, g), (h_prev, h))), (&mut right[done..done + n], ((h_prev, h), (g_prev, g)))] {
                        mix(out, late_l, late_r, [dry_prev, dry], [late_prev * a.0, late * a.1], [late_prev * b.0, late * b.1]);
                        if self.er.is_some() {
                            mix(out, er_l, er_r, [1.0, 1.0], [er_prev * a.0, er_level * a.1], [er_prev * b.0, er_level * b.1]);
                        }
                    }
                }
                ReturnLayout::Surround51 | ReturnLayout::Surround71 => {}
            }
            self.levels_prev = self.levels;
            self.width_prev = self.width;
            done += n;
        }
    }

    /// The 5.1 and 7.1 kernels (`0x14145EC30`, `0x14145FA20`): the same
    /// input chain as [`Self::process`] on the mask's downmix, three late
    /// pairs (front, center, rear: each unit adds into the pair's side its
    /// index picks, `0x141462CD0`), six DC filters, and the output mix:
    /// front and rear at their level × width gains (each right channel the
    /// swapped gains; 7.1's side pair repeats the back pair), the early
    /// reflections on the front and rear (the rear's after the front-back
    /// delay), the center and LFE from the center pair at their level ×
    /// `0.707106` with no reflections.
    fn process_surround(&mut self, planes: &mut [f32], frames: usize) {
        let tone = self.params.enable_tone;
        let mask = self.layout.mask();
        let has_er = self.er.is_some();
        let mut done = 0;
        while done < frames {
            let n = (frames - done).min(CHUNK);
            let [input, late_in, fl, fr, cl, cr, rl, rr, er_l, er_r, er_rl, er_rr] = &mut *self.scratch;
            let (input, late_in) = (&mut input[..n], &mut late_in[..n]);
            let (fl, fr, cl, cr, rl, rr) = (&mut fl[..n], &mut fr[..n], &mut cl[..n], &mut cr[..n], &mut rl[..n], &mut rr[..n]);
            let (er_l, er_r, er_rl, er_rr) = (&mut er_l[..n], &mut er_r[..n], &mut er_rl[..n], &mut er_rr[..n]);
            downmix(planes, frames, done, mask, self.input_center, self.input_lfe, input);
            for f in self.filters.iter_mut().filter(|f| tone && f.position == 3) {
                f.run(input);
            }
            match self.reverb_delay.as_mut() {
                Some(d) => {
                    for (o, &x) in late_in.iter_mut().zip(input.iter()) {
                        *o = d.tick(x);
                    }
                }
                None => late_in.copy_from_slice(input),
            }
            if let Some(d) = self.er_delay.as_mut() {
                d.run(input);
            }
            if let Some(er) = self.er.as_mut() {
                er.run(input, er_l, er_r);
                let mut pending = self.filters.iter_mut().filter(|f| tone && f.position == 1);
                while let (Some(fl), Some(fr)) = (pending.next(), pending.next()) {
                    fl.run(er_l);
                    fr.run(er_r);
                }
                match self.er_rear.as_mut() {
                    Some([dl, dr]) => {
                        for ((o, &x), (p, &y)) in er_rl.iter_mut().zip(er_l.iter()).zip(er_rr.iter_mut().zip(er_r.iter())) {
                            *o = dl.tick(x);
                            *p = dr.tick(y);
                        }
                    }
                    None => {
                        er_rl.copy_from_slice(er_l);
                        er_rr.copy_from_slice(er_r);
                    }
                }
            }
            for a in &mut self.diffusers {
                a.run(late_in);
            }
            for f in self.filters.iter_mut().filter(|f| tone && f.position == 2) {
                f.run(late_in);
            }
            for b in [&mut *fl, &mut *fr, &mut *cl, &mut *cr, &mut *rl, &mut *rr] {
                b.fill(0.0);
            }
            for (j, u) in self.units.iter_mut().enumerate() {
                u.input.run(late_in);
                let outs = if j & 1 == 0 { [&mut *fl, &mut *cl, &mut *rl] } else { [&mut *fr, &mut *cr, &mut *rr] };
                u.run3(late_in, outs);
            }
            for (dc, b) in self.dc.iter_mut().zip([&mut *fl, &mut *fr, &mut *cl, &mut *cr, &mut *rl, &mut *rr]) {
                dc.run(b, self.dc_gain, self.dc_r);
            }
            let [dry, er_level, late] = self.levels;
            let [dry_prev, er_prev, late_prev] = self.levels_prev;
            let [front, rear, center, lfe] = self.speakers;
            let [front_prev, rear_prev, center_prev, lfe_prev] = self.speakers_prev;
            let (g_prev, h_prev) = width_gains(self.width_prev);
            let (g, h) = width_gains(self.width);
            let span = |p: usize| p * frames + done..p * frames + done + n;
            // A side pair: `(late level, early level)` prev/now products
            // and the left/right gain swap.
            let side = |planes: &mut [f32], p: usize, level: (f32, f32), right: bool, late_pair: (&[f32], &[f32]), er_pair: Option<(&[f32], &[f32])>| {
                let (lp, ln) = (level.0 * late_prev, late * level.1);
                let (ga, gb) = if right { ((h_prev, h), (g_prev, g)) } else { ((g_prev, g), (h_prev, h)) };
                let out = &mut planes[span(p)];
                mix(out, late_pair.0, late_pair.1, [dry_prev, dry], [lp * ga.0, ln * ga.1], [lp * gb.0, ln * gb.1]);
                if let Some((el, er)) = er_pair {
                    let (ep, en) = (level.0 * er_prev, er_level * level.1);
                    mix(out, el, er, [1.0, 1.0], [ep * ga.0, en * ga.1], [ep * gb.0, en * gb.1]);
                }
            };
            let front_er = has_er.then_some((&*er_l, &*er_r));
            let rear_er = has_er.then_some((&*er_rl, &*er_rr));
            side(planes, 0, (front_prev, front), false, (fl, fr), front_er);
            side(planes, 1, (front_prev, front), true, (fl, fr), front_er);
            let mut next = 2;
            if mask & 4 != 0 {
                let (a, b) = ((center_prev * late_prev) * CENTER, (late * center) * CENTER);
                mix(&mut planes[span(2)], cl, cr, [dry_prev, dry], [a, b], [a, b]);
                next = 3;
            }
            let rears = if mask & 0x600 != 0 { 4 } else { 2 };
            for k in 0..rears {
                side(planes, next + k, (rear_prev, rear), k & 1 == 1, (rl, rr), rear_er);
            }
            if mask & 8 != 0 {
                let (a, b) = ((lfe_prev * late_prev) * CENTER, (late * lfe) * CENTER);
                mix(&mut planes[span(next + rears)], cl, cr, [dry_prev, dry], [a, b], [a, b]);
            }
            self.levels_prev = self.levels;
            self.speakers_prev = self.speakers;
            self.width_prev = self.width;
            done += n;
        }
    }
}

/// `0x14145BDE0`: the units' `count` delays (ms), spread between the
/// density's and room shape's bounds with the LCG, sorted.
fn unit_spread(count: usize, density: f32, shape: f32, t: &[f32; 11]) -> Vec<f32> {
    let longest = (((t[1] - t[0]) * 0.01) * density) + t[0];
    let ratio = (((t[4] - t[3]) * 0.01) * shape) + t[3];
    let shortest = ratio * longest;
    let range = ((longest - shortest) + longest) - shortest;
    let inv = 1.0 / count.saturating_sub(1).max(1) as f32;
    let rnd = t[2] * 2.328_306_4e-12;
    let mut seed: u32 = 7_032_007;
    let mut out: Vec<f32> = (0..count)
        .map(|i| {
            seed = lcg(seed);
            let base = (((i as f32) * range) * inv) + shortest;
            ((rnd * base) * (seed as f32)) + base
        })
        .collect();
    out.sort_by(f32::total_cmp);
    out
}

/// `0x14145BBD0`: the four diffusion delays (ms), sorted.
fn diffusion_delays(t: &[f32; 11]) -> Vec<f32> {
    let mut v = t[6];
    let rnd = t[7] * 2.328_306_4e-12;
    let mut seed: u32 = 3_072_007;
    let mut out: Vec<f32> = (0..4)
        .map(|_| {
            seed = lcg(seed);
            let value = ((rnd * v) * (seed as f32)) + v;
            v *= t[5] * 0.01;
            value
        })
        .collect();
    out.sort_by(f32::total_cmp);
    out
}
