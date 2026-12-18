//! Insert tests against the research fixtures (flanger.md, master-effects.md,
//! wwise-dsp.md §3, meter-ducking.md §1).

use blam_tags::audio::wwise::hirc_records::{EqBand, EqFilterKind, FlangerParams, MeterParams, Ml1Params, ParametricEqParams, PeakLimiterParams};

use super::*;

/// The H4 regeneration preset `18:1931535150` (flanger.md).
fn regen(enable_lfo: bool) -> FlangerParams {
    FlangerParams {
        delay_ms: 14.9,
        dry: 1.0,
        feedforward: -1.0,
        feedback: -0.35,
        mod_depth_percent: 25.3,
        lfo_hz: 0.46,
        waveform: 0,
        smooth_percent: 34.0,
        pulse_width_percent: 59.0,
        phase_offset_deg: 68.0,
        phase_mode: 2,
        phase_spread_deg: 115.0,
        output_db: 0.0,
        wet_dry_percent: 100.0,
        enable_lfo,
        process_center: true,
        process_lfe: false,
    }
}

/// Run `signal` on the left channel (right silent) through `f` in blocks of
/// `block` frames; returns the left and right outputs.
fn run(effect: &mut Effect, signal: &[f32], block: usize) -> (Vec<f32>, Vec<f32>) {
    let mut left = Vec::new();
    let mut right = Vec::new();
    for chunk in signal.chunks(block) {
        let mut buf: Vec<f32> = chunk.iter().flat_map(|&v| [v, 0.0]).collect();
        effect.process(&mut buf, chunk.len());
        left.extend(buf.iter().step_by(2));
        right.extend(buf.iter().skip(1).step_by(2));
    }
    (left, right)
}

#[test]
fn flanger_sizes_match_the_native_structure() {
    assert_eq!(flanger_sizes(14.9, 0.253, 48_000), (716, 180, 2456));
}

/// Modulation off: echoes every 716 frames, `1, −1.35, 0.4725, −0.165375`.
#[test]
fn unmodulated_flanger_impulse() {
    let mut f = Effect::Flanger(Box::new(Flanger::new(regen(false), 48_000)));
    let mut signal = vec![0.0f32; 4096];
    signal[0] = 1.0;
    let (left, _) = run(&mut f, &signal, 256);
    let nonzero: Vec<usize> = left.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(i, _)| i).collect();
    assert_eq!(nonzero, vec![0, 716, 1432, 2148, 2864, 3580]);
    for (i, want) in [(0, 1.0), (716, -1.35), (1432, 0.4725), (2148, -0.165_375)] {
        assert!((left[i] - want).abs() < 1e-6, "{i}: {}", left[i]);
    }
}

/// Modulated: the first echoes at 673 (left, 68°) and 720 (right, 183°),
/// the two samples of each summing to −1.35; identical at 128 and 1,024
/// frames a call.
#[test]
fn modulated_flanger_echoes_and_block_size() {
    let mut signal = vec![0.0f32; 4096];
    signal[0] = 1.0;
    let mut f = Effect::Flanger(Box::new(Flanger::new(regen(true), 48_000)));
    // Both channels get the impulse.
    let mut buf: Vec<f32> = signal.iter().flat_map(|&v| [v, v]).collect();
    f.process(&mut buf, 4096);
    let left: Vec<f32> = buf.iter().step_by(2).copied().collect();
    let right: Vec<f32> = buf.iter().skip(1).step_by(2).copied().collect();
    let first = |v: &[f32]| v.iter().enumerate().skip(1).find(|(_, x)| **x != 0.0).map(|(i, _)| i);
    assert!(first(&left).is_some_and(|i| (672..=674).contains(&i)), "{:?}", first(&left));
    assert!(first(&right).is_some_and(|i| (719..=721).contains(&i)), "{:?}", first(&right));
    let l = first(&left).unwrap_or(0);
    assert!((left[l] + left[l + 1] + 1.35).abs() < 0.01);
    let tone: Vec<f32> = (0..8192).map(|i| 0.2 * (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin()).collect();
    let mut a = Effect::Flanger(Box::new(Flanger::new(regen(true), 48_000)));
    let mut b = Effect::Flanger(Box::new(Flanger::new(regen(true), 48_000)));
    assert_eq!(run(&mut a, &tone, 128), run(&mut b, &tone, 1024));
}

/// Bypass entered resets once: the delay lines clear (no stale echo after
/// reactivation) and the oscillator phase holds (flanger.md "Regeneration
/// transitions"; masks 6 → 2 → 6 on bus 4220180592).
#[test]
fn a_bypassed_flanger_clears_its_lines_and_keeps_its_phase() {
    let slot = |e| InsertSlot::new(2, 1_931_535_150, fx_plugin::FLANGER, e, Vec::new());
    let mut chain = InsertChain::new(vec![slot(Effect::Flanger(Box::new(Flanger::new(regen(true), 48_000))))], 0x02);
    let mut buf = vec![0.0f32; 512];
    buf[0] = 1.0;
    buf[1] = 1.0;
    chain.process(&mut buf, 256);
    let Effect::Flanger(f) = &chain.slots()[0].effect else { panic!() };
    let phase = f.phase;
    chain.set_mask(0x06);
    let mut silent = vec![0.0f32; 512];
    chain.process(&mut silent, 256);
    assert!(silent.iter().all(|v| *v == 0.0));
    let Effect::Flanger(f) = &chain.slots()[0].effect else { panic!() };
    assert!(f.rings.iter().all(|r| r.iter().all(|v| *v == 0.0)));
    assert_eq!(f.phase, phase);
    chain.set_mask(0x02);
    for _ in 0..8 {
        let mut silent = vec![0.0f32; 512];
        chain.process(&mut silent, 256);
        assert!(silent.iter().all(|v| *v == 0.0), "stale echo");
    }
}

fn eq(bands: [(EqFilterKind, f32, f32, f32, bool); 3]) -> ParametricEqParams {
    ParametricEqParams { bands: bands.map(|(kind, gain_db, frequency_hz, q, enabled)| EqBand { kind, gain_db, frequency_hz, q, enabled }), output_db: 0.0, process_lfe: false }
}

/// The coefficient designs of `verify_inserts.py` `check_eq` and the
/// cascaded recurrence; a disabled band is identity.
#[test]
fn eq_bands_follow_the_measured_designs() {
    let [b0, b1, b2, r1, r2] = eq_band_coefficients(EqFilterKind::HighPass, 0.0, 100.0, 0.7, 48_000.0).expect("hp");
    let t = (std::f64::consts::PI * 100.0 / 48_000.0).tan();
    let b = 1.0 / (1.0 + std::f64::consts::SQRT_2 * t + t * t);
    assert!((f64::from(b0) - b).abs() < 1e-7 && (f64::from(b1) + 2.0 * b).abs() < 1e-7 && b2 == b0);
    assert!((f64::from(r1) - 2.0 * (1.0 - t * t) * b).abs() < 1e-6);
    assert!((f64::from(r2) + (1.0 - std::f64::consts::SQRT_2 * t + t * t) * b).abs() < 1e-6);
    // A 0 dB peaking band is identity.
    let k = eq_band_coefficients(EqFilterKind::PeakingEq, 0.0, 1000.0, 1.0, 48_000.0).expect("peak");
    assert!((k[0] - 1.0).abs() < 1e-6 && (k[1] + k[3]).abs() < 1e-6 && (k[2] + k[4]).abs() < 1e-6);
    assert_eq!(eq_band_coefficients(EqFilterKind::LowShelf, 3.0, 100.0, 1.0, 48_000.0), None);
    // The processed impulse equals the scalar recurrence of the two bands.
    let params = eq([(EqFilterKind::HighPass, 0.0, 120.0, 0.7, true), (EqFilterKind::PeakingEq, -6.0, 2500.0, 1.4, true), (EqFilterKind::PeakingEq, 9.0, 50.0, 1.0, false)]);
    let mut e = Effect::Eq(Box::new(ParametricEq::new(params, 48_000)));
    let mut signal = vec![0.0f32; 256];
    signal[0] = 1.0;
    let (left, right) = run(&mut e, &signal, 64);
    let mut want = signal.clone();
    for (kind, g, f, q) in [(EqFilterKind::HighPass, 0.0, 120.0, 0.7), (EqFilterKind::PeakingEq, -6.0, 2500.0, 1.4)] {
        let c = eq_band_coefficients(kind, g, f, q, 48_000.0).expect("band");
        let (mut x1, mut x2, mut y1, mut y2) = (0.0f32, 0.0, 0.0, 0.0);
        for v in &mut want {
            let y = c[0] * *v + c[1] * x1 + c[2] * x2 + c[3] * y1 + c[4] * y2;
            (x2, x1, y2, y1) = (x1, *v, y1, y);
            *v = y;
        }
    }
    assert!(left.iter().zip(&want).all(|(a, b)| (a - b).abs() < 2e-6));
    assert!(right.iter().all(|v| *v == 0.0), "a plane's impulse stays in its plane");
}

/// Sparse slots: slots 1 and 3 hold distinct EQs; `0x02` runs 3 alone,
/// `0x08` runs 1 alone, `0x0a` and `0x10` neither (wwise-dsp.md §3).
#[test]
fn sparse_slots_keep_their_bypass_bits() {
    let make = |gain: f32| {
        let params = eq([(EqFilterKind::PeakingEq, gain, 1000.0, 1.0, true), (EqFilterKind::PeakingEq, 0.0, 1000.0, 1.0, false), (EqFilterKind::PeakingEq, 0.0, 1000.0, 1.0, false)]);
        Effect::Eq(Box::new(ParametricEq::new(params, 48_000)))
    };
    let first = |mask: u8| {
        let mut chain = InsertChain::new(vec![InsertSlot::new(3, 2, fx_plugin::PARAMETRIC_EQ, make(-12.0), Vec::new()), InsertSlot::new(1, 1, fx_plugin::PARAMETRIC_EQ, make(6.0), Vec::new())], mask);
        let mut buf = vec![0.0f32; 16];
        buf[0] = 1.0;
        chain.process(&mut buf, 8);
        buf[0]
    };
    let (all, only3, only1, none, bypass_all) = (first(0), first(0x02), first(0x08), first(0x0a), first(0x10));
    assert_eq!((none, bypass_all), (1.0, 1.0));
    assert!(only3 < 1.0 && only1 > 1.0 && all != only1 && all != only3);
}

/// Bus `3331757876`'s active limiter: lookahead .01 s (first output 480),
/// .4672856 before, .3024099 on the −2 dBFS plateau (linked: the quiet
/// right channel's gain), recovering to .4340713 at 20,000 and .4658072
/// at 40,000 (the fitted release within .002).
#[test]
fn peak_limiter_follows_the_bus_probe() {
    let params = PeakLimiterParams { threshold_db: -6.0, ratio: 18.8, lookahead_s: 0.01, release_s: 0.25, output_db: -6.6, process_lfe: true, channel_link: true };
    let mut l = Effect::Limiter(Box::new(PeakLimiter::new(params, 48_000)));
    let mut left: Vec<f32> = Vec::new();
    let mut right: Vec<f32> = Vec::new();
    for block in 0..160 {
        let level = 10f32.powf(if (20..40).contains(&block) { -2.0 } else { -24.0 } / 20.0);
        let mut buf: Vec<f32> = (0..256).flat_map(|_| [level, 0.01]).collect();
        l.process(&mut buf, 256);
        left.extend(buf.iter().step_by(2));
        right.extend(buf.iter().skip(1).step_by(2));
    }
    assert_eq!(left.iter().position(|v| *v != 0.0), Some(480));
    assert_eq!(right.iter().position(|v| *v != 0.0), Some(480));
    let r: f32 = right[3000];
    assert!((r * 100.0 - 0.467_285_6).abs() < 1e-5, "{}", r * 100.0);
    assert!(right[5120] < right[5119], "the linked gain drops before the loud input arrives");
    assert!((right[9000] * 100.0 - 0.302_409_9).abs() < 5e-4, "{}", right[9000] * 100.0);
    assert!((right[20000] * 100.0 - 0.434_071_3).abs() < 3e-3, "{}", right[20000] * 100.0);
    assert!((right[40000] * 100.0 - 0.465_807_2).abs() < 2e-3, "{}", right[40000] * 100.0);
}

#[test]
fn ml1_delay_by_rate() {
    assert_eq!([32_000, 44_100, 48_000, 96_000].map(ml1_delay_frames), [37, 51, 55, 112]);
}

/// The H4 master ML1 (`19:962982656`: ceiling −0.1, threshold 0, knee 30,
/// release 80, mode 3): a 0.5 impulse comes out at frame 55 as 0.49370781;
/// the level step 0.1 → 2 → 0.1 gives 0.098742, 0.987343 and 0.056426 at
/// frames 900, 6,000 and 8,000 (master-effects.md).
#[test]
fn ml1_matches_the_master_probes() {
    let params = Ml1Params { ceiling_db: -0.1, threshold_db: 0.0, knee_percent: 30.0, release_ms: 80.0, mode: 3 };
    let mut m = Effect::Ml1(Box::new(Ml1::new(params, 48_000)));
    let mut signal = vec![0.0f32; 512];
    signal[0] = 0.5;
    let (left, right) = run(&mut m, &signal, 256);
    assert_eq!(left.iter().position(|v| *v != 0.0), Some(55));
    assert!((left[55] - 0.493_707_8).abs() < 1e-6, "{}", left[55]);
    assert!(right.iter().all(|v| *v == 0.0));
    let mut m = Effect::Ml1(Box::new(Ml1::new(params, 48_000)));
    let mut out: Vec<f32> = Vec::new();
    for block in 0..8 {
        let mut buf: Vec<f32> = (0..1024).flat_map(|i| [if (1024..6144).contains(&(block * 1024 + i)) { 2.0 } else { 0.1 }, 0.01]).collect();
        m.process(&mut buf, 1024);
        out.extend(buf.iter().step_by(2));
    }
    let o: f32 = out[900];
    assert!((o - 0.098_742).abs() < 1e-5);
    assert!((out[6000] - 0.987_343).abs() < 2e-4, "{}", out[6000]);
    assert!((out[8000] - 0.056_426).abs() < 1.5e-3, "{}", out[8000]);
}

/// Meter `684175458` (RMS, attack 20 ms, hold and release 300 ms, −48…0):
/// unity on the left for blocks 0–23 of 256 frames, then silence: −45.33333
/// at block 0, 0 at 17 and 80, −0.17778 at 81, −9.95556 at 136, −48 at
/// 351 (meter-ducking.md §1; RMS of one channel at unity reads 0 dB).
#[test]
fn meter_envelope_matches_the_measured_example() {
    let mut m = Meter::new(MeterParams { attack_s: 0.02, release_s: 0.3, min_db: -48.0, max_db: 0.0, hold_s: 0.3, mode: 1, game_parameter: 3_900_692_991 });
    let mut values = Vec::new();
    for block in 0..352 {
        let v = if block < 24 { 1.0 } else { 0.0 };
        let buf: Vec<f32> = (0..256).flat_map(|_| [v, 0.0]).collect();
        m.process(&buf, 256);
        values.push(m.step(256, 48_000));
    }
    for (block, want) in [(0, -45.333_33), (17, 0.0), (80, 0.0), (81, -0.177_78), (136, -9.955_56), (351, -48.0)] {
        assert!((values[block] - want).abs() < 1e-3, "block {block}: {}", values[block]);
    }
}

/// Mixers: a child adds into its parent at its output gain, the parent into
/// the pre-master mix; the master chain runs last; a gain change moves
/// across the block from the previous value, first frame at the previous.
#[test]
fn mixers_route_children_through_parents_to_the_master() {
    let mut g = InsertGraph::default();
    let parent = g.add(2, InsertChain::default(), None);
    let child = g.add(1, InsertChain::default(), Some(parent));
    g.ensure(4);
    g.set_output_gain(child, 0.5);
    g.set_output_gain(parent, 0.25);
    g.begin_span(4);
    g.add_input(child, &[1.0; 8], 4);
    let mut premaster = vec![0.0f32; 8];
    g.process(&mut premaster, 4);
    assert!(premaster.iter().all(|v| (*v - 0.125).abs() < 1e-7));
    // A ramp: 0.5 → 1.0 across the block, the first frame at 0.5.
    g.set_output_gain(child, 1.0);
    g.begin_span(4);
    g.add_input(child, &[1.0; 8], 4);
    let mut premaster = vec![0.0f32; 8];
    g.process(&mut premaster, 4);
    assert!((premaster[0] - 0.125).abs() < 1e-7);
    assert!(premaster[6] > premaster[0] && premaster[6] < 0.25);
    // The master ML1 delays the whole mix.
    let ml1 = Effect::Ml1(Box::new(Ml1::new(Ml1Params { ceiling_db: -0.1, threshold_db: 0.0, knee_percent: 30.0, release_ms: 80.0, mode: 3 }, 48_000)));
    g.set_master(3, InsertChain::new(vec![InsertSlot::new(0, 9, fx_plugin::MCDSP_ML1, ml1, Vec::new())], 0x02));
    g.begin_span(4);
    g.add_input(child, &[1.0; 8], 4);
    let mut premaster = vec![0.0f32; 8];
    g.process(&mut premaster, 4);
    assert!(premaster.iter().all(|v| *v == 0.0));
    let rows = g.coverage();
    assert!(rows.iter().any(|r| r.stage == "McDSP ML1" && r.status == CoverageStatus::MeasuredApproximation));
}

/// Convolution (not registered) passes the bus signal unchanged, no delay
/// or tail (convolution.md: 96/96 blocks identical), and is reported.
#[test]
fn convolution_passes_unchanged() {
    let mut e = Effect::new(fx_plugin::CONVOLUTION_REVERB, None, 48_000);
    let mut buf = vec![0.5f32, -0.25, 0.0, 0.0];
    e.process(&mut buf, 2);
    assert_eq!(buf, vec![0.5, -0.25, 0.0, 0.0]);
    assert_eq!(e.coverage().0, CoverageStatus::Bypassed);
}

/// flanger.md "Modulation and channel selection": on 5.1 every full-range
/// plane echoes, the LFE (processing off) passes unchanged; front left
/// keeps the stereo left's phase (68°, first echo near 673) and back right
/// the stereo right's (183°, near 720).
#[test]
fn a_surround_flanger_leaves_the_lfe_alone() {
    let mut f = Effect::Flanger(Box::new(Flanger::new(regen(true), 48_000)));
    f.set_layout(OutputLayout::Surround51);
    let mut buf = vec![0.0f32; 4096 * 6];
    buf[..6].fill(1.0);
    f.process(&mut buf, 4096);
    let plane = |c: usize| -> Vec<f32> { buf.iter().skip(c).step_by(6).copied().collect() };
    let first = |v: &[f32]| v.iter().enumerate().skip(1).find(|(_, x)| **x != 0.0).map(|(i, _)| i);
    assert!(first(&plane(0)).is_some_and(|i| (672..=674).contains(&i)), "{:?}", first(&plane(0)));
    assert!(first(&plane(5)).is_some_and(|i| (719..=721).contains(&i)), "{:?}", first(&plane(5)));
    for c in [1, 2, 4] {
        assert!(first(&plane(c)).is_some(), "plane {c} echoes");
    }
    let lfe = plane(3);
    assert_eq!(lfe[0], 1.0);
    assert!(lfe.iter().skip(1).all(|&v| v == 0.0), "the LFE is untouched");
}

/// surround.md "Linked dynamics": ML1 on 5.1 links every channel, the LFE
/// included: an overload on the LFE alone reduces the front left as much.
#[test]
fn ml1_links_the_lfe_on_surround() {
    let params = Ml1Params { ceiling_db: -0.1, threshold_db: 0.0, knee_percent: 30.0, release_ms: 80.0, mode: 3 };
    let mut m = Effect::Ml1(Box::new(Ml1::new(params, 48_000)));
    m.set_layout(OutputLayout::Surround51);
    let mut buf: Vec<f32> = (0..1024).flat_map(|_| [0.01f32, 0.01, 0.01, 2.0, 0.01, 0.01]).collect();
    m.process(&mut buf, 1024);
    let last = &buf[1023 * 6..];
    let ratio_front = last[0] / 0.01;
    let ratio_lfe = last[3] / 2.0;
    assert!((ratio_front - ratio_lfe).abs() < 1e-4, "{ratio_front} {ratio_lfe}");
    assert!(ratio_front < 0.6);
}
