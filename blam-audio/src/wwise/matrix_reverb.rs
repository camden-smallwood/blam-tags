//! Wwise Matrix Reverb (`0x730003`) as Halo 4 and Halo 2 Anniversary
//! multiplayer run it: a port of the plug-in's native code in
//! `halo4_tag_test` (H2AMP's counterparts are the same routines `0x2950`
//! lower; both builds rendered byte-identical outputs for every preset).
//!
//! | Native | What |
//! |---|---|
//! | `0x14142D450` | parameter load: dry and wet `10^(dB/20)` |
//! | `0x14142DB50` | init: rate, send-mode flag, DC control `1 − 62.831856/rate` |
//! | `0x14142DC10` | delay lengths, kernel by channel mask and delay count |
//! | `0x14142D700` | process: feedback and tone coefficients, aux dry zeroing (`0x14142D9E6`) |
//! | `0x141438950` | reset |
//! | `0x141434160` / `0x141434550` / `0x141432EF0` / `0x141433700` | mono (mask 4) kernels, 4/8/12/16 lines |
//! | `0x141437E80` / `0x1414382F0` / `0x141436AD0` / `0x141437380` | stereo (mask 3) kernels |
//! | `0x14142F9F0` / `0x14142FFF0` / `0x14142E050` / `0x14142EBE0` | 5.1 with the LFE (mask `0x3F`) |
//! | `0x141432110` / `0x1414326D0` / `0x141430890` / `0x141431380` | 5.1 without it (`0x37`: the LFE plane zeroed on an aux bus) |
//! | `0x141435F60` / `0x141436420` / `0x141434B20` / `0x141435400` | any other mask (7.1: `0x63F`, `0x637`), taps from `0x141E7EAA0` |
//!
//! The surround kernels differ from the stereo one only in their input sum
//! (each family's own association) and their output taps (a sign row per
//! plane and four-line group); the network is the same. Verified for the
//! line counts the games' presets use (16 and 8) against the native
//! kernels (`reverb_tests.rs`).
//!
//! The network is a feedback delay network of 4, 8, 12 or 16 lines, each
//! with a one-pole damping filter, a Householder-style feedback (every
//! line gets the sum of all filtered outputs times `−2/N`), a rotation by
//! one line, a DC blocker and a pre-delay on the input and a first-order
//! tone corrector. Every operation is in single precision in the native
//! order (the kernels' four-wide lanes are reproduced lane by lane; lane
//! additions are commutative, so only the association of the cross-lane
//! sums matters, and it is kept). The coefficient set-up is in double
//! precision as the native's is.

/// The default delay table, milliseconds (`0x141E7E9F0`, H2AMP `0x141E7DD00`;
/// identical in both builds).
const DEFAULT_DELAYS_MS: [f32; 16] = [13.62, 15.66, 17.52, 19.02, 20.83, 22.6, 24.05, 24.78, 25.6, 26.09, 26.55, 26.91, 28.04, 29.09, 29.9, 30.86];

/// `0x1425FA3E8`: the feedback conversion's constant (the native's
/// literal, `ln 10 / 4`).
const Q_SCALE: f64 = 0.575_646_273_248_511_5;

/// The first output tap signs (`xmmword_141E7EA40`): mono and the stereo left.
const TAP_LEFT: [f32; 4] = [1.0, -1.0, 1.0, -1.0];
/// The stereo right output tap signs (`xmmword_141E7EA50`).
const TAP_RIGHT: [f32; 4] = [1.0, 1.0, -1.0, -1.0];

/// The bank's Matrix Reverb block (`<ffIfffBI` then the custom delays):
/// what `0x14142D450` loads.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixReverbParams {
    /// Decay time, seconds.
    pub decay_s: f32,
    /// HF ratio.
    pub hf_ratio: f32,
    /// Delay line count (the native kernels exist for 4, 8, 12 and 16).
    pub delay_count: u32,
    /// Dry level, dB.
    pub dry_db: f32,
    /// Wet level, dB.
    pub wet_db: f32,
    /// Pre-delay, seconds (wwise-dsp.md: "Pre-delay is seconds").
    pub pre_delay_s: f32,
    /// Process the LFE channel.
    pub process_lfe: bool,
    /// The delay mode's custom delays, milliseconds (`None`: the default table).
    pub custom_delays_ms: Option<Vec<f32>>,
}

impl MatrixReverbParams {
    /// Parse the bank block. `None` when it is too short.
    pub fn parse(blob: &[u8]) -> Option<Self> {
        let f = |at: usize| blob.get(at..at + 4).and_then(|b| <[u8; 4]>::try_from(b).ok()).map(f32::from_le_bytes);
        let u = |at: usize| blob.get(at..at + 4).and_then(|b| <[u8; 4]>::try_from(b).ok()).map(u32::from_le_bytes);
        let delay_count = u(8)?;
        let mode = u(25)?;
        // `0x14142D450`: the custom array is read only in mode 1.
        let custom_delays_ms = if mode == 1 { Some((0..delay_count as usize).map(|i| f(29 + i * 4)).collect::<Option<Vec<f32>>>()?) } else { None };
        Some(MatrixReverbParams { decay_s: f(0)?, hf_ratio: f(4)?, delay_count, dry_db: f(12)?, wet_db: f(16)?, pre_delay_s: f(20)?, process_lfe: *blob.get(24)? != 0, custom_delays_ms })
    }
}

/// The channel layout an auxiliary reverb instance runs on: the channel
/// mask of the bus buffer the effect processes in place.
///
/// The game gives every bus, auxiliary buses included, the output
/// device's mask (every bus in both games' Init banks has channel config
/// 0, so `0x14140BCF0` inherits the parent's mask, then the device's; the
/// XAudio2 sink `0x14140F120` picks `0x3` below four device channels,
/// `0x3F` for four to six, `0x63F` above): stereo, 5.1 or 7.1. Mono is
/// the plug-ins' mask 4, which no Halo 4 / H2AMP bus has; it is kept for
/// the research vectors.
///
/// Planes are in the Wwise pipeline order: the mask's channels by
/// ascending bit with the LFE last (`0x141463C40`, `0x14145EC30`): 5.1 is
/// front left, front right, center, back left, back right, LFE; 7.1 adds
/// side left and side right before the LFE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReturnLayout {
    /// Channel mask 4 (one center plane).
    Mono,
    /// Channel mask 3 (left and right planes).
    Stereo,
    /// Channel mask `0x3F`: L, R, C, BL, BR, LFE.
    Surround51,
    /// Channel mask `0x63F`: L, R, C, BL, BR, SL, SR, LFE.
    Surround71,
}

impl ReturnLayout {
    pub fn channels(self) -> usize {
        match self {
            ReturnLayout::Mono => 1,
            ReturnLayout::Stereo => 2,
            ReturnLayout::Surround51 => 6,
            ReturnLayout::Surround71 => 8,
        }
    }

    /// The channel mask the native process call sees.
    pub fn mask(self) -> u32 {
        match self {
            ReturnLayout::Mono => 0x4,
            ReturnLayout::Stereo => 0x3,
            ReturnLayout::Surround51 => 0x3F,
            ReturnLayout::Surround71 => 0x63F,
        }
    }

    /// Whether the last plane is the LFE.
    pub fn has_lfe(self) -> bool {
        self.mask() & 8 != 0
    }
}

/// How a kernel sums its input planes into the network's one input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputSum {
    /// The one plane (mask 4).
    Mono,
    /// `l + r` (mask 3).
    Stereo,
    /// `((p2 + p5) + p4) + ((p0 + p1) + p3)` (mask `0x3F`, `0x14142F9F0`
    /// family).
    Six,
    /// `(p2 + p3) + ((p0 + p1) + p4)` (mask `0x37`, `0x141432110` family).
    Five,
    /// `((p0 + p1) + p2) + …` (any other mask, `0x141435F60` family).
    Sequential,
}

/// One output plane's tap signs, one four-lane row per four-line group.
type Taps = [[f32; 4]; 4];

const fn same(row: [f32; 4]) -> Taps {
    [row, row, row, row]
}

const fn neg(row: [f32; 4]) -> [f32; 4] {
    [-row[0], -row[1], -row[2], -row[3]]
}

/// `xmmword_141E7EA60`, `…EA70`, `…EA80`, `…EA90`: the surround kernels'
/// other sign rows (with [`TAP_LEFT`] = `…EA40` and [`TAP_RIGHT`] =
/// `…EA50`; `…EA30` is −1 and multiplies rows into their negations).
const TAP_EA60: [f32; 4] = [-1.0, 1.0, 1.0, -1.0];
const TAP_EA70: [f32; 4] = [-1.0, -1.0, -1.0, 1.0];
const TAP_EA80: [f32; 4] = [1.0, 1.0, -1.0, 1.0];
const TAP_EA90: [f32; 4] = [1.0, -1.0, -1.0, -1.0];

/// The `0x3F` and `0x37` kernels' planes (`0x14142EBE0`, `0x14142FFF0`,
/// `0x141431380`; the 8-line kernels use the first two groups): L, R, C,
/// BL, BR, LFE.
const TAPS_51: [Taps; 6] = [
    same(TAP_LEFT),
    same(TAP_RIGHT),
    same(TAP_EA60),
    [TAP_EA70, TAP_EA80, neg(TAP_RIGHT), TAP_RIGHT],
    [TAP_EA90, neg(TAP_EA70), neg(TAP_EA60), neg(TAP_LEFT)],
    [TAP_RIGHT, neg(TAP_RIGHT), TAP_RIGHT, neg(TAP_RIGHT)],
];

/// The generic kernels' per-plane table (`0x141E7EAA0`, 64 bytes a plane;
/// `0x141435400`, `0x141436420` and their 4/12-line siblings).
const TAPS_TABLE: [Taps; 8] = [
    same([1.0, -1.0, 1.0, -1.0]),
    same([1.0, 1.0, -1.0, -1.0]),
    same([-1.0, 1.0, 1.0, -1.0]),
    [[-1.0, -1.0, -1.0, 1.0], [1.0, 1.0, -1.0, 1.0], [-1.0, -1.0, 1.0, 1.0], [1.0, 1.0, -1.0, -1.0]],
    [[1.0, -1.0, -1.0, -1.0], [1.0, 1.0, -1.0, 1.0], [1.0, -1.0, -1.0, 1.0], [-1.0, 1.0, -1.0, 1.0]],
    [[1.0, -1.0, 1.0, 1.0], [1.0, -1.0, -1.0, -1.0], [-1.0, 1.0, 1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]],
    [[1.0, 1.0, -1.0, 1.0], [-1.0, -1.0, -1.0, 1.0], [-1.0, 1.0, -1.0, 1.0], [1.0, -1.0, 1.0, -1.0]],
    [[1.0, 1.0, -1.0, -1.0], [-1.0, -1.0, 1.0, 1.0], [1.0, 1.0, -1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]],
];

/// The kernel `0x14142DC10` picks for `layout`: its input sum and one tap
/// set per plane it writes. The mask loses its LFE unless the preset
/// processes it.
fn kernel_for(layout: ReturnLayout, process_lfe: bool) -> (InputSum, Vec<Taps>) {
    let mask = if process_lfe { layout.mask() } else { layout.mask() & !8 };
    match mask {
        0x3 => (InputSum::Stereo, vec![same(TAP_LEFT), same(TAP_RIGHT)]),
        0x4 => (InputSum::Mono, vec![same(TAP_LEFT)]),
        0x37 => (InputSum::Five, TAPS_51[..5].to_vec()),
        0x3F => (InputSum::Six, TAPS_51.to_vec()),
        m => (InputSum::Sequential, TAPS_TABLE[..(m.count_ones() as usize).min(8)].to_vec()),
    }
}

/// `10^(dB/20)` as the loaders convert: `powf(10, dB × 0.05f)`. The
/// single-precision power is evaluated in double and rounded, as the
/// research harness's math service does.
pub(super) fn db_to_amplitude(db: f32) -> f32 {
    10f64.powf(f64::from(db * 0.05)) as f32
}

/// One delay line's length: truncate `float(float(ms × .001) × rate)`, make
/// it odd, then step by two past every value with an odd divisor below
/// the first candidate's `floor(√) + 1` (`0x14142DC10`).
fn delay_length(ms: f32, rate: u32) -> u32 {
    let mut v = ((ms * 0.001) * rate as f32) as i32;
    if v & 1 == 0 {
        v += 1;
    }
    let bound = (f64::from(v)).sqrt() as i32 + 1;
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
    v.max(1) as u32
}

/// One delay line: a ring read before it is written.
#[derive(Debug, Clone)]
struct Line {
    buffer: Vec<f32>,
    pos: usize,
}

impl Line {
    fn new(length: usize) -> Self {
        Line { buffer: vec![0.0; length.max(1)], pos: 0 }
    }

    #[inline]
    fn read(&self) -> f32 {
        self.buffer.get(self.pos).copied().unwrap_or(0.0)
    }

    #[inline]
    fn write(&mut self, v: f32) {
        if let Some(slot) = self.buffer.get_mut(self.pos) {
            *slot = v;
        }
        self.pos += 1;
        if self.pos >= self.buffer.len() {
            self.pos = 0;
        }
    }

    fn clear(&mut self) {
        self.buffer.fill(0.0);
    }
}

/// The Matrix Reverb parameter object as the plug-in holds it
/// (`0x14142D450` loads it, `0x14142D320` writes one value): the levels as
/// amplitude, the delay mode and the sixteen-entry delay array (`+40`),
/// which `0x14142DC10` fills from the default table in mode 0.
#[derive(Debug, Clone, PartialEq)]
struct Live {
    decay_s: f32,
    hf_ratio: f32,
    /// `10^(dB/20)` at the write (+16, +20).
    dry: f32,
    wet: f32,
    delay_count: u32,
    pre_delay_s: f32,
    process_lfe: bool,
    mode: u32,
    delays_ms: [f32; 16],
    /// The structural flag (+104).
    dirty: bool,
}

impl Live {
    fn load(params: &MatrixReverbParams) -> Self {
        let mut delays_ms = [0.0f32; 16];
        let mode = u32::from(params.custom_delays_ms.is_some());
        let source: &[f32] = params.custom_delays_ms.as_deref().unwrap_or(&DEFAULT_DELAYS_MS[..]);
        for (d, &v) in delays_ms.iter_mut().zip(source) {
            *d = v;
        }
        Live { decay_s: params.decay_s, hf_ratio: params.hf_ratio, dry: db_to_amplitude(params.dry_db), wet: db_to_amplitude(params.wet_db), delay_count: params.delay_count, pre_delay_s: params.pre_delay_s, process_lfe: params.process_lfe, mode, delays_ms, dirty: true }
    }
}

/// A running Matrix Reverb instance.
///
/// **Parameter changes** ([`Self::set_param`], [`Self::set_params`]), as the
/// native's write (`0x14142D320`) and process call (`0x14142D700`) take
/// them:
///
/// | Ids | What happens |
/// |---|---|
/// | 0 decay, 1 HF ratio | stored; every process call compares them with the values its coefficients came from (`+32`, `+36`) and recomputes the line filters and tone corrector when they differ; no history is cleared |
/// | 3 dry, 4 wet (dB) | stored as amplitude; the kernel ramps from the last call's levels (`+572`, `+576`) to these across the whole call (an auxiliary instance's dry is zeroed first) |
/// | 2 delay count, 5 pre-delay, 6 process LFE, 7 delay mode, 8–23 custom delays | the structural flag: the next call reallocates the lines and the pre-delay, picks the kernel for the mask and the count (`0x14142DC10`) and resets every history (`0x141438950`) |
///
/// After a structural change the line filters are recomputed only when
/// the decay or HF ratio also differ from the values they came from: the
/// native's coefficient cache is not cleared by `0x14142DC10`, so with the
/// same decay the lines keep their previous coefficients, index for index
/// (a line past the previous count keeps whatever that index last held:
/// zero here [inferred: the instance's initial memory is not traced]).
#[derive(Debug, Clone)]
pub struct MatrixReverb {
    layout: ReturnLayout,
    rate: u32,
    aux: bool,
    /// The parameter object.
    params: Live,
    /// The decay and HF ratio the coefficients came from (+32, +36).
    coefficients_for: (f32, f32),
    /// The kernel's input sum and the taps of each plane it writes.
    input: InputSum,
    taps: Vec<Taps>,
    /// An auxiliary instance whose preset leaves the LFE out zeroes the
    /// LFE plane before the kernel (`0x14142D700`).
    zero_lfe: bool,
    /// Sorted delay lengths, samples (instance +80).
    lengths: Vec<u32>,
    lines: Vec<Line>,
    /// Feedback filter coefficients (+368, +432), sixteen slots.
    alpha: [f32; 16],
    beta: [f32; 16],
    /// Each line's filtered output last sample (+496…).
    filtered: Vec<f32>,
    /// Tone corrector (+68, +72) and its previous input (+76).
    tone: [f32; 2],
    tone_prev: f32,
    /// DC blocker coefficient (+568), previous input (+560) and output (+564).
    dc: f32,
    dc_x: f32,
    dc_y: f32,
    /// Pre-delay ring (`trunc(pre_delay × rate)` samples; none when zero).
    pre_delay: Option<Line>,
    /// The levels the kernel ramps from (+572 dry, +576 wet) and to.
    dry_prev: f32,
    wet_prev: f32,
    dry: f32,
    wet: f32,
    /// `−2/N` (the kernels' feedback scale).
    feedback: f32,
}

impl MatrixReverb {
    /// An instance for `params` at `rate` on `layout`; `aux`: the effect
    /// sits on an auxiliary bus, whose context zeroes the dry coefficient
    /// on every process call (`0x14142D9E6`, wwise-dsp.md §2). `None` when
    /// the delay count has no native kernel (only 4, 8, 12 and 16 do:
    /// `0x14142DC10` leaves the kernel unset otherwise).
    pub fn new(params: &MatrixReverbParams, rate: u32, layout: ReturnLayout, aux: bool) -> Option<Self> {
        let n = params.delay_count as usize;
        if !matches!(n, 4 | 8 | 12 | 16) {
            return None;
        }
        if params.custom_delays_ms.as_ref().is_some_and(|c| c.len() < n) {
            return None;
        }
        let live = Live::load(params);
        // `0x14142DB50`.
        let dc = 1.0 - (62.831_856_f32 / rate as f32);
        // The init's levels: the ramp starts at them (+572, +576).
        let (dry, wet) = (if aux { 0.0 } else { live.dry }, live.wet);
        let mut m = MatrixReverb {
            layout,
            rate,
            aux,
            params: live,
            coefficients_for: (f32::NAN, f32::NAN),
            input: InputSum::Mono,
            taps: Vec::new(),
            zero_lfe: false,
            lengths: Vec::new(),
            lines: Vec::new(),
            alpha: [0.0; 16],
            beta: [0.0; 16],
            filtered: Vec::new(),
            tone: [0.0; 2],
            tone_prev: 0.0,
            dc,
            dc_x: 0.0,
            dc_y: 0.0,
            pre_delay: None,
            dry_prev: dry,
            wet_prev: wet,
            dry,
            wet,
            feedback: 0.0,
        };
        m.rebuild();
        m.update_coefficients();
        Some(m)
    }

    /// Write one parameter by id (`0x14142D320`): `value` is the four bytes
    /// handed to the plug-in (floats as they are, the count and mode as
    /// `u32`, the LFE switch as the first byte's truth: the native copies
    /// the bytes). The next [`Self::process`] call applies it (type doc).
    /// `false` for an id past the delay array (the native writes past its
    /// object; not modelled).
    pub fn set_param(&mut self, id: u16, value: [u8; 4]) -> bool {
        let f = f32::from_le_bytes(value);
        let p = &mut self.params;
        match id {
            0 => p.decay_s = f,
            1 => p.hf_ratio = f,
            2 => {
                p.delay_count = u32::from_le_bytes(value);
                p.dirty = true;
            }
            3 => p.dry = db_to_amplitude(f),
            4 => p.wet = db_to_amplitude(f),
            5 => {
                p.pre_delay_s = f;
                p.dirty = true;
            }
            6 => {
                p.process_lfe = value[0] != 0;
                p.dirty = true;
            }
            7 => {
                p.mode = u32::from_le_bytes(value);
                p.dirty = true;
            }
            8..=23 => {
                p.delays_ms[usize::from(id - 8)] = f;
                p.dirty = true;
            }
            _ => return false,
        }
        self.load_levels();
        true
    }

    /// Load a whole block (`0x14142D450`): every value replaced (the custom
    /// delays only in mode 1) and the structural flag set, so the next call
    /// reallocates and resets the network.
    pub fn set_params(&mut self, params: &MatrixReverbParams) {
        let p = &mut self.params;
        p.decay_s = params.decay_s;
        p.hf_ratio = params.hf_ratio;
        p.delay_count = params.delay_count;
        p.dry = db_to_amplitude(params.dry_db);
        p.wet = db_to_amplitude(params.wet_db);
        p.pre_delay_s = params.pre_delay_s;
        p.process_lfe = params.process_lfe;
        p.mode = u32::from(params.custom_delays_ms.is_some());
        if let Some(custom) = &params.custom_delays_ms {
            for (d, &v) in p.delays_ms.iter_mut().zip(custom) {
                *d = v;
            }
        }
        p.dirty = true;
        self.load_levels();
    }

    /// The levels the kernel ramps to: the parameter object's (an
    /// auxiliary instance's dry is zeroed before every kernel call).
    fn load_levels(&mut self) {
        self.dry = if self.aux { 0.0 } else { self.params.dry };
        self.wet = self.params.wet;
    }

    /// `0x14142DC10` then the reset (`0x141438950`): the delay lengths (the
    /// default table in mode 0, written into the array), the pre-delay, the
    /// kernel for the mask and count, every history cleared and every
    /// position at the start. A count with no kernel keeps the previous
    /// structure: the native leaves its kernel pointer and reads lines it
    /// freed, which has no defined output (no bank or RTPC reaches it).
    fn rebuild(&mut self) {
        self.params.dirty = false;
        let n = self.params.delay_count as usize;
        if !matches!(n, 4 | 8 | 12 | 16) {
            return;
        }
        if self.params.mode == 0 {
            self.params.delays_ms[..n].copy_from_slice(&DEFAULT_DELAYS_MS[..n]);
        }
        let mut lengths: Vec<u32> = self.params.delays_ms[..n].iter().map(|&ms| delay_length(ms, self.rate)).collect();
        lengths.sort_unstable();
        let pre = (self.rate as f32 * self.params.pre_delay_s) as i32;
        self.pre_delay = (pre > 0).then(|| Line::new(pre as usize));
        self.lines = lengths.iter().map(|&l| Line::new(l as usize)).collect();
        self.lengths = lengths;
        let (input, taps) = kernel_for(self.layout, self.params.process_lfe);
        self.input = input;
        self.taps = taps;
        self.zero_lfe = self.aux && !self.params.process_lfe && self.layout.has_lfe();
        self.feedback = -2.0 / n as f32;
        self.filtered = vec![0.0; n];
        self.tone_prev = 0.0;
        self.dc_x = 0.0;
        self.dc_y = 0.0;
    }

    /// `0x14142D700`'s coefficient step: the line filters and the tone
    /// corrector when the decay or HF ratio differ from the values they came
    /// from (the first call always computes them).
    fn update_coefficients(&mut self) {
        let key = (self.params.decay_s, self.params.hf_ratio);
        if key.0 == self.coefficients_for.0 && key.1 == self.coefficients_for.1 {
            return;
        }
        let (alpha, beta, tone) = coefficients(&self.lengths, self.rate, key.0, key.1);
        self.alpha[..alpha.len()].copy_from_slice(&alpha);
        self.beta[..beta.len()].copy_from_slice(&beta);
        self.tone = tone;
        self.coefficients_for = key;
    }

    /// The sorted delay lengths, samples.
    pub fn lengths(&self) -> &[u32] {
        &self.lengths
    }

    /// The feedback filter coefficients `(alpha, beta)` per line.
    pub fn coefficients(&self) -> (&[f32], &[f32]) {
        let n = self.lengths.len();
        (&self.alpha[..n], &self.beta[..n])
    }

    /// The pre-delay, samples.
    pub fn pre_delay_frames(&self) -> usize {
        self.pre_delay.as_ref().map_or(0, |l| l.buffer.len())
    }

    pub fn layout(&self) -> ReturnLayout {
        self.layout
    }

    /// Clear every history (`0x141438950`); positions are kept, as the
    /// native's are.
    pub fn reset(&mut self) {
        for line in &mut self.lines {
            line.clear();
        }
        if let Some(p) = self.pre_delay.as_mut() {
            p.clear();
        }
        self.filtered.fill(0.0);
        self.tone_prev = 0.0;
        self.dc_x = 0.0;
        self.dc_y = 0.0;
    }

    /// Process `frames` frames in place. `planes` holds the layout's
    /// planes one after another, each `frames` long (the native buffer with
    /// capacity equal to its valid frames).
    ///
    /// Parameter writes since the last call take effect here, in the
    /// native's order (`0x14142D700`): a structural change (the network
    /// rebuilt and reset), the LFE plane zeroed, the coefficients, then the
    /// kernel with the levels ramped from the last call's.
    pub fn process(&mut self, planes: &mut [f32], frames: usize) {
        if frames == 0 || planes.len() < frames * self.layout.channels() {
            return;
        }
        if self.params.dirty {
            self.rebuild();
        }
        self.update_coefficients();
        if self.zero_lfe {
            let last = self.layout.channels() - 1;
            planes[last * frames..(last + 1) * frames].fill(0.0);
        }
        let step = 1.0 / frames as f32;
        let dry_step = (self.dry - self.dry_prev) * step;
        let wet_step = (self.wet - self.wet_prev) * step;
        let (mut dry, mut wet) = (self.dry_prev, self.wet_prev);
        let n = self.lines.len();
        let groups = n / 4;
        let mut y = [0.0f32; 16];
        let mut f = [0.0f32; 16];
        for i in 0..frames {
            // The lines' damped outputs.
            for (j, line) in self.lines.iter().enumerate() {
                if let (Some(yj), Some(&a), Some(&b), Some(&prev)) = (y.get_mut(j), self.alpha.get(j), self.beta.get(j), self.filtered.get(j)) {
                    *yj = (line.read() * a) + (b * prev);
                }
            }
            self.filtered.copy_from_slice(y.get(..n).unwrap_or(&[]));
            // Lane sums across the groups, in group order; the taps' sign
            // rows may differ per group (the surround kernels').
            let lane_sum = |taps: Option<&Taps>| -> [f32; 4] {
                let mut acc = [0.0f32; 4];
                for g in 0..groups {
                    for (k, a) in acc.iter_mut().enumerate() {
                        let v = y.get(g * 4 + k).copied().unwrap_or(0.0);
                        let v = taps.map_or(v, |t| v * t[g][k]);
                        *a = if g == 0 { v } else { *a + v };
                    }
                }
                acc
            };
            let horizontal = |a: [f32; 4]| (a[1] + a[3]) + (a[0] + a[2]);
            dry += dry_step;
            wet += wet_step;
            let total = horizontal(lane_sum(None));
            let c = total * self.feedback;
            for (fj, yj) in f.iter_mut().zip(y.iter()).take(n) {
                *fj = yj + c;
            }
            // The input, then each written plane: `(x × dry) + (taps × wet)`.
            let mut xs = [0.0f32; 8];
            for (p, xp) in xs.iter_mut().enumerate().take(self.taps.len()) {
                *xp = planes.get(p * frames + i).copied().unwrap_or(0.0);
            }
            let x = match self.input {
                InputSum::Mono => xs[0],
                InputSum::Stereo => xs[0] + xs[1],
                InputSum::Six => ((xs[2] + xs[5]) + xs[4]) + ((xs[0] + xs[1]) + xs[3]),
                InputSum::Five => (xs[2] + xs[3]) + ((xs[0] + xs[1]) + xs[4]),
                InputSum::Sequential => xs.iter().take(self.taps.len()).skip(1).fold(xs[0], |acc, &v| acc + v),
            };
            for (p, taps) in self.taps.iter().enumerate() {
                if let Some(o) = planes.get_mut(p * frames + i) {
                    *o = (xs[p] * dry) + (horizontal(lane_sum(Some(taps))) * wet);
                }
            }
            // DC blocker, pre-delay, tone corrector.
            self.dc_y = ((self.dc * self.dc_y) + x) - self.dc_x;
            self.dc_x = x;
            let delayed = match self.pre_delay.as_mut() {
                Some(p) => {
                    let v = p.read();
                    p.write(self.dc_y);
                    v
                }
                None => self.dc_y,
            };
            let t = (self.tone[0] * delayed) + (self.tone[1] * self.tone_prev);
            self.tone_prev = delayed;
            // Each line takes the next line's feedback (a rotation by one).
            for (j, line) in self.lines.iter_mut().enumerate() {
                line.write(t + f.get((j + 1) % n).copied().unwrap_or(0.0));
            }
        }
        self.dry_prev = self.dry;
        self.wet_prev = self.wet;
    }
}

/// The feedback filters and tone corrector (`0x14142D700`), in double as
/// the native computes them: `g = 0.001^(L/(rate × T))`,
/// `q = 0.5756… × log10 g`, `k = 1 − H²` (limited by the longest line),
/// `beta = q k`, `alpha = (1 − beta) g`; tone `b = (1 − 1/H)/(1/H + 1)`,
/// `c0 = 1/(1 − b)`, `c1 = −b/(1 − b)`.
fn coefficients(lengths: &[u32], rate: u32, decay: f32, hf: f32) -> (Vec<f32>, Vec<f32>, [f32; 2]) {
    let per_sample = 1.0 / f64::from(rate);
    let inv_h = 1.0 / f64::from(hf);
    let mut k = 1.0 - 1.0 / (inv_h * inv_h);
    let gain = |l: u32| 0.001f64.powf((f64::from(l) * per_sample) / f64::from(decay));
    if let Some(&last) = lengths.last() {
        let q = gain(last).log10() * Q_SCALE;
        if q * k > 1.0 {
            k = 1.0 / q;
        }
    }
    let mut alpha = Vec::with_capacity(lengths.len());
    let mut beta = Vec::with_capacity(lengths.len());
    for &l in lengths {
        let g = gain(l);
        let b = (g.log10() * Q_SCALE) * k;
        alpha.push(((1.0 - b) * g) as f32);
        beta.push(b as f32);
    }
    let b = (1.0 - inv_h) / (inv_h + 1.0);
    let one_minus = 1.0 - b;
    let tone = [(1.0 / one_minus) as f32, ((-1.0 / one_minus) * b) as f32];
    (alpha, beta, tone)
}
