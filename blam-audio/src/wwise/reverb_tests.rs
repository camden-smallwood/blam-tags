//! The auxiliary reverbs against the game's own code: reference vectors
//! the research harness (Baboon `docs/preview-audio-research/verify_reverb.py`
//! and `verify_returns.py`: Unicorn executing the loaders, factories,
//! initialization, reset and processing routines from `halo4_tag_test`
//! and `halo2a_tag_test`, which rendered byte-identical outputs) produced
//! for the presets below. Each case compares the whole rendered output by
//! SHA-256 (a 16-hex-digit prefix over the little-endian `f32` bytes) and
//! its first nonzero sample bit for bit, so a pass means a maximum
//! absolute difference of zero. The first five presets are wwise-dsp.md
//! §2's reference table (its 12-digit hash prefixes are these hashes'
//! first twelve digits).
//!
//! Inputs, at 48 kHz, as the harness fed them: a unit impulse (mono 12,288
//! frames in 256-frame calls; stereo 8,192 frames into the left plane in
//! 256-frame calls), the harness noise (`s = (s·1103515245 + 12345) & 0x7fffffff`,
//! `(s >> 8)/2²³ − ½`; mono 8,192 frames, seed 12345, 1,024-frame calls;
//! stereo 4,096 frames, seeds 7 and 99, 512-frame calls). Auxiliary
//! (send-mode) instances except `insert`, an ordinary instance (2,048
//! frames). Stereo outputs are hashed as the left plane then the right.

use blam_tags::audio::wwise::hirc_records::fx_plugin;

use super::aux_reverb::{AuxReverb, AuxReverbParams};
use super::matrix_reverb::{MatrixReverb, MatrixReverbParams, ReturnLayout};
use super::roomverb::{RoomVerb, RoomVerbParams};

/// SHA-256 (FIPS 180-4), for comparing whole outputs with the harness.
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// The 16-digit SHA-256 prefix of `samples` as little-endian `f32` bytes.
fn digest(samples: &[f32]) -> String {
    let bytes: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    sha256(&bytes).iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).expect("hex")).collect()
}

/// The harness's noise.
fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345) & 0x7fff_ffff;
            ((s >> 8) as f64 / f64::from(1u32 << 23) - 0.5) as f32
        })
        .collect()
}

fn impulse(n: usize, value: f32) -> Vec<f32> {
    let mut v = vec![0.0; n];
    v[0] = value;
    v
}

fn l2(v: &[f32]) -> f64 {
    v.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt()
}

enum Instance {
    Matrix(Box<MatrixReverb>),
    Room(Box<RoomVerb>),
}

fn instance(blob: &[u8], layout: ReturnLayout, aux: bool) -> Instance {
    if blob.len() == 186 {
        Instance::Room(Box::new(RoomVerb::new(&RoomVerbParams::parse(blob).expect("RoomVerb block"), 48_000, layout, aux).expect("RoomVerb instance")))
    } else {
        Instance::Matrix(Box::new(MatrixReverb::new(&MatrixReverbParams::parse(blob).expect("Matrix block"), 48_000, layout, aux).expect("Matrix instance")))
    }
}

/// Render `inputs` (one plane per channel) in `call`-frame process calls,
/// as the harness did; the output planes one after another.
fn render(inst: &mut Instance, inputs: &[Vec<f32>], call: usize) -> Vec<f32> {
    let n = inputs[0].len();
    let mut out = vec![Vec::with_capacity(n); inputs.len()];
    let mut at = 0;
    while at < n {
        let size = call.min(n - at);
        let mut planes: Vec<f32> = inputs.iter().flat_map(|p| p[at..at + size].iter().copied()).collect();
        match inst {
            Instance::Matrix(m) => m.process(&mut planes, size),
            Instance::Room(r) => r.process(&mut planes, size),
        }
        for (c, o) in out.iter_mut().enumerate() {
            o.extend_from_slice(&planes[c * size..(c + 1) * size]);
        }
        at += size;
    }
    out.concat()
}

/// One preset's reference outputs.
struct Preset {
    id: u32,
    block: &'static str,
    /// Mono impulse: hash, first nonzero sample, its bits.
    impulse: (&'static str, usize, u32),
    noise: &'static str,
    stereo_left: &'static str,
    /// `None`: all zero (the return starts after the 4,096 frames).
    stereo_noise: Option<&'static str>,
    insert: &'static str,
}

const PRESETS: [Preset; 8] = [
    Preset { id: 1_762_182_865, block: "333333406666b640080000009a99e9c00000b0c1000000000100000000", impulse: ("06aad831cc4914a6", 653, 0x3e41df85), noise: "ed34066ad647d30d", stereo_left: "935f5e760c9996cb", stereo_noise: Some("f08633a6d8778b86"), insert: "af39aceec41a911d" },
    Preset { id: 2_774_004_234, block: "9a99993f0000804010000000000000000000f0c1000000000100000000", impulse: ("f9591090b535c853", 653, 0x3d537e63), noise: "bc20d4a5aa1196e5", stereo_left: "957ef0a8e782771e", stereo_noise: Some("f2f29d318e752767"), insert: "f71ee87fc4376fc3" },
    Preset {
        id: 579_710_628,
        block: "6666e63f3333c34010000000000000006666f2c100000000010100000085eb21415c8f2a41ec511841ec513841d7a38a41cdcc844166668c41713d8a41cdcc984152b8804166669841ae479f41ec51b04152b8bc413333cb4148e1ae41",
        impulse: ("dc8cac19cda1fc00", 457, 0x3d8f4f33),
        noise: "e0172fc9e6b8a322",
        stereo_left: "91c6e45b88f9bd30",
        stereo_noise: Some("0f75bb910e0cc7f1"),
        insert: "b6a7973eefcee9c8",
    },
    Preset {
        id: 632_662_379,
        block: "00002040000060400000484200003443000000000000c8420000803f0000000000007a440000803f0000000000401c460000803f0000000000000000000000009a99c0c200000000000090c1000070c1010e0000000000c84200002041000000000000a0420000c8420800000000030000000000000003000000010000000300000002000000000000009a99c0c2000000410000484200000040cdcccc3dcdcc4c3f00008442000070410000a040000020420000c84200004842",
        impulse: ("48726bcae2d93144", 4, 0x3a9c6a30),
        noise: "12e746b193ac10d1",
        stereo_left: "017cb2102be00e36",
        stereo_noise: Some("2320379813bc8922"),
        insert: "d02eb2915a2c6ab0",
    },
    Preset {
        id: 3_358_449_491,
        block: "0000003f000010400000c84200000000000020410000fa4300002041000060c10000fa450000a0400000a0c000401c460000803f0000000000000000000000009a99c0c200000000000020c10000c8c1011e0000000000c041000020410000204100004842000000000800000001030000000100000003000000010000000300000001000000000000009a99c0c2000000410000484200000040cdcccc3dcdcc4c3f00008442000070410000a040000020420000c84200004842",
        impulse: ("8a8e9ec0b57974cb", 888, 0x3dbf6480),
        noise: "d72c0f1adec8ae9a",
        stereo_left: "bc5c15833a6a0389",
        stereo_noise: Some("e1d94c5fa5d7acbf"),
        insert: "17193e3243ba4ca8",
    },
    // Tone filters on: a low shelf after diffusion (position 2), peaking
    // and high shelf on the input; 16 units.
    Preset {
        id: 1_779_105_057,
        block: "00000040333373400000944200001b43000080c00000dc420000803f0000c040008084449a9939400000204000401c460000803f0000000000000000000000000000c0c200000000000040c00000c0c0010a00000000000c4200002c42000080400000c842000028421000000001020000000000000003000000010000000300000002000000000000000000c0c2000000410000484200000040cdcccc3dcdcc4c3f00008442000070410000a040000020420000c84200004842",
        impulse: ("afc7e6a8ffa7a461", 4, 0x3c2856e0),
        noise: "3c4fc140978a8b1a",
        stereo_left: "5cc3f350d379224d",
        stereo_noise: Some("5dba43cfb5b2db5a"),
        insert: "4fce7185f3c15f31",
    },
    // 12 units, tone filters on, an eight-second decay.
    Preset {
        id: 204_348_560,
        block: "00000041000080400000c842000034430000e0c000007a430000803f000040c00080bb450000803f000070c10000fa450000803f0000000000000000000000009a99c0c2000000000000a0c1000090c101050000000000c8420000a041000000000000a0420000c8420c00000001030000000000000003000000010000000300000002000000000000009a99c0c2000000410000484200000040cdcccc3dcdcc4c3f00008442000070410000a040000020420000c84200004842",
        impulse: ("3742733df9013b28", 4, 0x383076c0),
        noise: "3758bf99cf69a2a5",
        stereo_left: "3453badde86ef84b",
        stereo_noise: Some("5a0a2a0f96ef073f"),
        insert: "43740b7270da639e",
    },
    // Sixteen lines and a 0.1 s pre-delay.
    Preset { id: 194_430_279, block: "0000803f3333c3401000000000000000333301c2cdcccc3d0100000000", impulse: ("28fd34882fc9b1a3", 5453, 0x3d3393bf), noise: "05c623c15380e2ec", stereo_left: "23874e2c86ee53e8", stereo_noise: None, insert: "161ee712006a049c" },
];

/// Every preset and case matches the native output bit for bit.
#[test]
fn the_ported_reverbs_render_the_native_returns() {
    for p in &PRESETS {
        let blob = unhex(p.block);
        let id = p.id;
        let mono = render(&mut instance(&blob, ReturnLayout::Mono, true), &[impulse(12_288, 1.0)], 256);
        let first = mono.iter().position(|&v| v != 0.0).expect("a return");
        assert_eq!((digest(&mono).as_str(), first, mono[first].to_bits()), p.impulse, "{id} impulse");
        assert_eq!(digest(&render(&mut instance(&blob, ReturnLayout::Mono, true), &[noise(8_192, 12_345)], 1_024)), p.noise, "{id} noise");
        let left = render(&mut instance(&blob, ReturnLayout::Stereo, true), &[impulse(8_192, 1.0), vec![0.0; 8_192]], 256);
        assert_eq!(digest(&left), p.stereo_left, "{id} stereo left impulse");
        let both = render(&mut instance(&blob, ReturnLayout::Stereo, true), &[noise(4_096, 7), noise(4_096, 99)], 512);
        match p.stereo_noise {
            Some(h) => assert_eq!(digest(&both), h, "{id} stereo noise"),
            None => assert!(both.iter().all(|&v| v == 0.0), "{id} stereo noise"),
        }
        assert_eq!(digest(&render(&mut instance(&blob, ReturnLayout::Mono, false), &[impulse(2_048, 1.0)], 256)), p.insert, "{id} ordinary instance");
    }
}

/// `a11_hallway` (632662379) on a mono instance: the long response, a 0.25
/// impulse then four seconds of silence in 256-frame calls
/// (`verify_returns.py`): the research's hash and its four one-second L2
/// norms `.07398804`, `.00429363`, `.00022022`, `.00001261`.
fn hallway_long() -> Vec<f32> {
    let blob = unhex(PRESETS[3].block);
    render(&mut instance(&blob, ReturnLayout::Mono, true), &[impulse(192_000, 0.25)], 256)
}

#[test]
fn the_hallway_long_response_matches_its_one_second_norms() {
    let tail = hallway_long();
    assert_eq!(digest(&tail), "693320d1975c674d");
    let norms: Vec<f64> = tail.chunks(48_000).map(l2).collect();
    for (got, want) in norms.iter().zip([0.073_988_04, 0.004_293_63, 0.000_220_22, 0.000_012_61]) {
        assert!((got - want).abs() < 5e-9_f64.max(want * 1e-6), "{norms:?}");
    }
}

/// Muting one leg by setting only its serialized level to −1,000 dB: the
/// early leg first exceeds 1e−10 at sample 4, the late at 7,556, and their
/// sum is the full response's first 16,384 samples exactly.
#[test]
fn muting_one_leg_leaves_the_other_and_they_sum_to_the_whole() {
    let blob = unhex(PRESETS[3].block);
    let muted = |at: usize| {
        let mut b = blob.clone();
        b[at..at + 4].copy_from_slice(&(-1000.0f32).to_le_bytes());
        render(&mut instance(&b, ReturnLayout::Mono, true), &[impulse(16_384, 0.25)], 256)
    };
    // The late level is at byte 76, the early at 72.
    let (early, late) = (muted(76), muted(72));
    assert_eq!((digest(&early).as_str(), digest(&late).as_str()), ("59bf963fbf26d013", "83816b179173caca"));
    let above = |v: &[f32]| v.iter().position(|x| x.abs() > 1e-10);
    assert_eq!((above(&early), above(&late)), (Some(4), Some(7_556)));
    let whole = hallway_long();
    assert!(early.iter().zip(&late).zip(&whole).all(|((a, b), c)| (a + b).to_bits() == c.to_bits()));
}

/// A unit impulse into only the left plane of a stereo instance: distinct
/// left and right returns, L2 `.18752960` and `.17366912` over 16,384
/// frames (wwise-dsp.md §2; one mono response duplicated across speakers
/// cannot give this).
#[test]
fn a_left_impulse_into_a_stereo_instance_returns_on_both_sides() {
    let blob = unhex(PRESETS[3].block);
    let out = render(&mut instance(&blob, ReturnLayout::Stereo, true), &[impulse(16_384, 1.0), vec![0.0; 16_384]], 256);
    assert_eq!(digest(&out), "ffcfd86e4ea1c024");
    let (l, r) = out.split_at(16_384);
    assert!((l2(l) - 0.187_529_60).abs() < 5e-9 && (l2(r) - 0.173_669_12).abs() < 5e-9, "{} {}", l2(l), l2(r));
}

/// wwise-dsp.md "Matrix Reverb": the eight-line `1762182865` starts with
/// length 653, `alpha = .71149665`, `beta = .26421866`; the earliest return
/// is the pre-delay plus the shortest line; an ordinary instance keeps its
/// dry leg (`10^(−7.3/20)` = .43151906 at sample 0) and an auxiliary one
/// drops it.
#[test]
fn matrix_reverb_lines_and_coefficients_follow_the_native_set_up() {
    let params = MatrixReverbParams::parse(&unhex(PRESETS[0].block)).expect("block");
    let m = MatrixReverb::new(&params, 48_000, ReturnLayout::Mono, true).expect("instance");
    assert_eq!(m.lengths().len(), 8);
    assert_eq!(m.lengths()[0], 653);
    let (alpha, beta) = m.coefficients();
    assert!((alpha[0] - 0.711_496_65).abs() < 5e-9 && (beta[0] - 0.264_218_66).abs() < 5e-9, "{} {}", alpha[0], beta[0]);
    let blob = unhex(PRESETS[0].block);
    let insert = render(&mut instance(&blob, ReturnLayout::Mono, false), &[impulse(256, 1.0)], 256);
    let aux = render(&mut instance(&blob, ReturnLayout::Mono, true), &[impulse(256, 1.0)], 256);
    assert_eq!((insert[0], aux[0]), (0.431_519_06, 0.0));
    let custom = MatrixReverbParams::parse(&unhex(PRESETS[2].block)).expect("block");
    let m = MatrixReverb::new(&custom, 48_000, ReturnLayout::Mono, true).expect("instance");
    assert_eq!(m.lengths()[0] as usize + m.pre_delay_frames(), 457);
    // Only the native kernels' counts make an instance.
    let mut odd = params;
    odd.delay_count = 6;
    assert!(MatrixReverb::new(&odd, 48_000, ReturnLayout::Mono, true).is_none());
}

/// [`AuxReverb`] on spans of any length: Matrix Reverb returns exactly what
/// the plug-in renders, with no delay; RoomVerb returns what the plug-in
/// renders in its 256-frame chunks, one chunk later.
#[test]
fn the_aux_instance_keeps_the_native_chunks_on_any_span() {
    for p in [&PRESETS[0], &PRESETS[4]] {
        let blob = unhex(p.block);
        let params = AuxReverbParams::from_block(if blob.len() == 186 { fx_plugin::ROOMVERB } else { fx_plugin::MATRIX_REVERB }, &blob).expect("params");
        let (l, r) = (noise(4_096, 7), noise(4_096, 99));
        let native = render(&mut instance(&blob, ReturnLayout::Stereo, true), &[l.clone(), r.clone()], 256);
        let mut aux = AuxReverb::new(&params, 48_000, ReturnLayout::Stereo).expect("instance");
        let delay = aux.latency();
        assert_eq!(delay, if blob.len() == 186 { 256 } else { 0 });
        let mut got = vec![[0.0f32; 2]; 4_096];
        let mut at = 0;
        for span in [1usize, 7, 300, 13, 1_024, 5, 777].iter().cycle() {
            if at >= 4_096 {
                break;
            }
            let n = (*span).min(4_096 - at);
            aux.process(n, |i, f| f.copy_from_slice(&[l[at + i], r[at + i]]), |i, f| got[at + i] = [f[0], f[1]]);
            at += n;
        }
        for i in 0..4_096 {
            let want = if i < delay { [0.0, 0.0] } else { [native[i - delay], native[4_096 + i - delay]] };
            assert_eq!(got[i].map(f32::to_bits), want.map(f32::to_bits), "{} frame {i}", p.id);
        }
    }
}

/// A session reverb slot holding a Wwise aux bus runs the plug-in: an
/// impulse sent at its own level returns what the stereo instance returns.
#[test]
fn a_world_reverb_slot_with_an_effect_runs_the_plugin() {
    use crate::mix::reverb::{OwnSendTarget, RoomSlotParams, WorldReverb};
    let blob = unhex(PRESETS[1].block);
    let params = AuxReverbParams::from_block(fx_plugin::MATRIX_REVERB, &blob).expect("params");
    let room = blam_sim::sound::sound_commands::RoomParams {
        environment: "wwise aux bus 7 (Matrix Reverb)".to_owned(),
        room_db: 0.0,
        room_hf_db: 0.0,
        decay_time_s: 1.2,
        decay_hf_ratio: 1.0,
        reflections_db: 0.0,
        reflections_delay_s: 0.0,
        reverb_db: 0.0,
        reverb_delay_s: 0.0,
        diffusion: 1.0,
        density: 1.0,
        hf_reference_hz: 5000.0,
        transition_ms: 0.0,
    };
    let mut world = WorldReverb::new();
    world.set_rooms(&[RoomSlotParams { room, weight: 1.0, directional: None, effect: Some(params) }]);
    let frames = 1_024;
    let mut out = Vec::new();
    for block in 0..2 {
        let slot = world.slot_holding("wwise aux bus 7 (Matrix Reverb)").expect("a slot");
        if block == 0 {
            world.own_send_mut(OwnSendTarget::Slot(slot), frames).expect("own")[0] = 1.0;
        }
        let mut buf = vec![0.0f32; frames * 2];
        world.process(&vec![0.0; frames * 2], &mut buf, frames);
        out.extend(buf);
    }
    let native = render(&mut instance(&blob, ReturnLayout::Stereo, true), &[impulse(2_048, 1.0), vec![0.0; 2_048]], 1_024);
    for i in 0..2_048 {
        assert_eq!([out[i * 2], out[i * 2 + 1]].map(f32::to_bits), [native[i], native[2_048 + i]].map(f32::to_bits), "frame {i}");
    }
    assert!(out.iter().any(|&v| v != 0.0));
}

/// The banks' own blocks: every RoomVerb and Matrix Reverb the H4 packages
/// hold (15 Matrix, 61 RoomVerb ShareSets and one custom RoomVerb), parsed
/// from the loaded graph and rendered as a mono auxiliary impulse response,
/// matches the harness's hash of the native output, and so do its 5.1 and
/// 7.1 auxiliary returns ([`BANK_SURROUND`]); H2AMP's packages, where they
/// hold the same objects, too. Then the Highrise steam WEM
/// (`563206490`, first 16,384 frames) sent at 0.25 into `a11_hallway`
/// returns L2 `.49430495` (wwise-dsp.md §4).
#[test]
#[ignore = "needs the Halo 4 kit (and optionally H2AMP); set BLAM_TEST_H4EK / BLAM_TEST_H2AEK"]
fn the_banks_aux_reverbs_render_the_native_returns() {
    use super::test_graph::kit_graph;
    use blam_sim::sound::sound_banks::BankScope;
    use blam_tags::audio::wwise::hirc_records::HircObject;
    let check = |env: &str| -> Option<usize> {
        let tags = blam_tags::test_kits::kit_tags(env)?;
        let dir = tags.parent().unwrap_or(&tags).join("sound").join("pc");
        if !dir.is_dir() {
            blam_tags::test_kits::skip_missing(env, &dir);
            return None;
        }
        let graph = kit_graph(&dir, None, BankScope::All);
        let mut found = 0;
        for &(plugin, id, hash) in &BANK_PRESETS {
            let fx = graph.find(id, None, |o| match o {
                HircObject::FxShareSet(f) | HircObject::FxCustom(f) if f.plugin_id == plugin => Some(f),
                _ => None,
            });
            let Some((_, fx)) = fx else { continue };
            let params = AuxReverbParams::from_block(plugin, &fx.params).unwrap_or_else(|| panic!("{env} {id}: block"));
            let mono = match &params {
                AuxReverbParams::Matrix(m) => render(&mut Instance::Matrix(Box::new(MatrixReverb::new(m, 48_000, ReturnLayout::Mono, true).expect("instance"))), &[impulse(12_288, 1.0)], 256),
                AuxReverbParams::RoomVerb(r) => render(&mut Instance::Room(Box::new(RoomVerb::new(r, 48_000, ReturnLayout::Mono, true).expect("instance"))), &[impulse(12_288, 1.0)], 256),
            };
            assert_eq!(digest(&mono), hash, "{env} {id}");
            let &(_, h51, h71) = BANK_SURROUND.iter().find(|r| r.0 == id).unwrap_or_else(|| panic!("{id}: no surround row"));
            for (layout, want) in [(ReturnLayout::Surround51, h51), (ReturnLayout::Surround71, h71)] {
                let inputs: Vec<Vec<f32>> = (0..layout.channels()).map(|c| noise(8_192, 101 + c as u64)).collect();
                let out = match &params {
                    AuxReverbParams::Matrix(m) => render(&mut Instance::Matrix(Box::new(MatrixReverb::new(m, 48_000, layout, true).expect("instance"))), &inputs, 256),
                    AuxReverbParams::RoomVerb(r) => render(&mut Instance::Room(Box::new(RoomVerb::new(r, 48_000, layout, true).expect("instance"))), &inputs, 256),
                };
                assert_eq!(digest(&out), want, "{env} {id} {layout:?}");
            }
            found += 1;
        }
        Some(found)
    };
    if let Some(found) = check("BLAM_TEST_H4EK") {
        assert_eq!(found, BANK_PRESETS.len(), "every H4 preset is in the packages");
        eprintln!("H4 packages: all {found} presets matching");
        // Highrise steam, read where the research read it.
        let tags = blam_tags::test_kits::kit_tags("BLAM_TEST_H4EK").expect("kit");
        let pck = tags.parent().unwrap_or(&tags).join("sound").join("pc").join("sfxbank.pck");
        let bytes = std::fs::read(&pck).expect("sfxbank.pck");
        let wav = bytes.get(17_032_832..17_032_832 + 119_800).expect("the WEM's range");
        assert_eq!((&wav[..4], &wav[8..12]), (&b"RIFF"[..], &b"WAVE"[..]));
        let mut pos = 12;
        while &wav[pos..pos + 4] != b"data" {
            let n = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().expect("size")) as usize;
            pos += 8 + n + (n & 1);
        }
        let audio: Vec<f32> = wav[pos + 8..pos + 8 + 16_384 * 2].as_chunks::<2>().0.iter().map(|b| f32::from(i16::from_le_bytes(*b)) / 32_768.0).collect();
        let send: Vec<f32> = audio.iter().map(|&x| x * 0.25).collect();
        let wet = render(&mut instance(&unhex(PRESETS[3].block), ReturnLayout::Mono, true), &[send], 256);
        assert!((l2(&audio) - 14.993_012_65).abs() < 5e-8, "{}", l2(&audio));
        assert!((l2(&wet) - 0.494_304_95).abs() < 5e-9, "{}", l2(&wet));
        eprintln!("Highrise 0.25 send: return L2 {:.8}", l2(&wet));
    }
    if let Some(found) = check("BLAM_TEST_H2AEK") {
        eprintln!("H2AMP packages: {found} of the H4 presets present, each matching");
    }
}

/// The harness's hash of each H4 preset's mono auxiliary impulse response
/// (12,288 frames, 256-frame calls).
const BANK_PRESETS: [(u32, u32, &str); 77] = [
    (fx_plugin::MATRIX_REVERB, 194430279, "28fd34882fc9b1a3"),
    (fx_plugin::MATRIX_REVERB, 579710628, "dc8cac19cda1fc00"),
    (fx_plugin::MATRIX_REVERB, 849712246, "661c9483f1c80a02"),
    (fx_plugin::MATRIX_REVERB, 897956832, "e6fa51998d6d4987"),
    (fx_plugin::MATRIX_REVERB, 1385721971, "3bab388f5fe822d1"),
    (fx_plugin::MATRIX_REVERB, 1420435016, "27f8fda0c808139a"),
    (fx_plugin::MATRIX_REVERB, 1762182865, "06aad831cc4914a6"),
    (fx_plugin::MATRIX_REVERB, 2181512200, "94f5409d39b1a81a"),
    (fx_plugin::MATRIX_REVERB, 2428421133, "e8cb84d13edd71ce"),
    (fx_plugin::MATRIX_REVERB, 2470890700, "779b9c12b654399a"),
    (fx_plugin::MATRIX_REVERB, 2678169269, "9ed63eea010ccbd4"),
    (fx_plugin::MATRIX_REVERB, 2774004234, "f9591090b535c853"),
    (fx_plugin::MATRIX_REVERB, 3591992968, "5bc68556b1fe3025"),
    (fx_plugin::MATRIX_REVERB, 3626613389, "712918303b7a9f20"),
    (fx_plugin::MATRIX_REVERB, 4223801333, "957f817058c9851b"),
    (fx_plugin::ROOMVERB, 55468854, "0521992a9592d30a"),
    (fx_plugin::ROOMVERB, 204348560, "3742733df9013b28"),
    (fx_plugin::ROOMVERB, 243237646, "83cd525aa9333f7c"),
    (fx_plugin::ROOMVERB, 308545623, "dc262aa984e6f3cb"),
    (fx_plugin::ROOMVERB, 419791304, "40dc449fa3abe282"),
    (fx_plugin::ROOMVERB, 504735727, "d405d346a139a8fd"),
    (fx_plugin::ROOMVERB, 511213239, "2893ae62504a5555"),
    (fx_plugin::ROOMVERB, 513909961, "7d96fc0645758a0b"),
    (fx_plugin::ROOMVERB, 632662379, "48726bcae2d93144"),
    (fx_plugin::ROOMVERB, 943045935, "1b63ed4ec61619f8"),
    (fx_plugin::ROOMVERB, 950331144, "5361c083bf3820b8"),
    (fx_plugin::ROOMVERB, 1039746712, "6e5278f5c96af330"),
    (fx_plugin::ROOMVERB, 1094293695, "0521992a9592d30a"),
    (fx_plugin::ROOMVERB, 1120023984, "d28e09f6ae32565e"),
    (fx_plugin::ROOMVERB, 1174734581, "d28e09f6ae32565e"),
    (fx_plugin::ROOMVERB, 1338231228, "9591363563724010"),
    (fx_plugin::ROOMVERB, 1568478372, "8a8e9ec0b57974cb"),
    (fx_plugin::ROOMVERB, 1779105057, "afc7e6a8ffa7a461"),
    (fx_plugin::ROOMVERB, 1859184191, "f2846ba2218ae207"),
    (fx_plugin::ROOMVERB, 1912622986, "ff9a47f48c00974f"),
    (fx_plugin::ROOMVERB, 1919492929, "6e0da98f3e67898c"),
    (fx_plugin::ROOMVERB, 1976934139, "23e3ebfe3f4303e0"),
    (fx_plugin::ROOMVERB, 1987552062, "bbf6c2529cf7777d"),
    (fx_plugin::ROOMVERB, 2031312986, "dc262aa984e6f3cb"),
    (fx_plugin::ROOMVERB, 2146036289, "b294882807757bf0"),
    (fx_plugin::ROOMVERB, 2150513834, "76f64b2d5088d71a"),
    (fx_plugin::ROOMVERB, 2207902550, "e9e6968f17b10cca"),
    (fx_plugin::ROOMVERB, 2240977375, "a3abbbc442e21c9d"),
    (fx_plugin::ROOMVERB, 2301402382, "bea37bccda54f453"),
    (fx_plugin::ROOMVERB, 2357979263, "2d233cdb5c91d936"),
    (fx_plugin::ROOMVERB, 2376545619, "320854c56828e072"),
    (fx_plugin::ROOMVERB, 2508418657, "21cc546317d09f55"),
    (fx_plugin::ROOMVERB, 2608226927, "967a8750625c1de2"),
    (fx_plugin::ROOMVERB, 2639913514, "d43012e2feabf43d"),
    (fx_plugin::ROOMVERB, 2687564599, "e61c4ef8bdc70c4e"),
    (fx_plugin::ROOMVERB, 2709515428, "982da5c34ed6345f"),
    (fx_plugin::ROOMVERB, 2745517781, "31d2f763a615e700"),
    (fx_plugin::ROOMVERB, 2755417708, "fa98dbc6464f15ad"),
    (fx_plugin::ROOMVERB, 2794283347, "9591363563724010"),
    (fx_plugin::ROOMVERB, 2941706129, "1af42df7606a8a5a"),
    (fx_plugin::ROOMVERB, 3058378814, "86944183c624d6f0"),
    (fx_plugin::ROOMVERB, 3105108016, "f2846ba2218ae207"),
    (fx_plugin::ROOMVERB, 3241242238, "b193cabb7d2e65f4"),
    (fx_plugin::ROOMVERB, 3345737666, "08d6f316d859dc79"),
    (fx_plugin::ROOMVERB, 3358449491, "8a8e9ec0b57974cb"),
    (fx_plugin::ROOMVERB, 3377378141, "d43012e2feabf43d"),
    (fx_plugin::ROOMVERB, 3474677773, "1b63ed4ec61619f8"),
    (fx_plugin::ROOMVERB, 3562401382, "7338e42f5702673d"),
    (fx_plugin::ROOMVERB, 3603510286, "25cce6b47474c461"),
    (fx_plugin::ROOMVERB, 3615210340, "20c12ae6d466bdb2"),
    (fx_plugin::ROOMVERB, 3667255402, "48726bcae2d93144"),
    (fx_plugin::ROOMVERB, 3729232365, "429287c110a060b2"),
    (fx_plugin::ROOMVERB, 3841024088, "25cce6b47474c461"),
    (fx_plugin::ROOMVERB, 3913931133, "156965070cc1b429"),
    (fx_plugin::ROOMVERB, 3982115576, "fa98dbc6464f15ad"),
    (fx_plugin::ROOMVERB, 4046204030, "37f299542fbeaaad"),
    (fx_plugin::ROOMVERB, 4078223070, "af16eabcb1348d67"),
    (fx_plugin::ROOMVERB, 4109130869, "bea37bccda54f453"),
    (fx_plugin::ROOMVERB, 4137544809, "43c8ebe1e57f8994"),
    (fx_plugin::ROOMVERB, 4163625097, "458a16b3b9dac727"),
    (fx_plugin::ROOMVERB, 4231989006, "12c2e80be5a7e9f3"),
    (fx_plugin::ROOMVERB, 4259286322, "3fc8f768e05fb033"),
];

/// The surround inputs: the harness noise on every plane, seed `101 + plane`,
/// 8,192 frames in 256-frame calls (`surr_dump.py`).
fn surround_render(blob: &[u8], layout: ReturnLayout) -> Vec<f32> {
    let inputs: Vec<Vec<f32>> = (0..layout.channels()).map(|c| noise(8_192, 101 + c as u64)).collect();
    render(&mut instance(blob, layout, true), &inputs, 256)
}

/// The game's aux-bus masks on surround outputs (`0x3F` on 5.1, `0x63F` on
/// 7.1: every bus inherits the device's mask, `0x14140BCF0`; the XAudio2
/// sink picks it, `0x14140F120`): the presets above on auxiliary instances
/// with the harness noise on every plane, hashed plane after plane in the
/// pipeline order (L, R, C, BL, BR, [SL, SR,] LFE), against the native
/// `0x14145EC30` / `0x14145FA20` (RoomVerb) and the Matrix Reverb kernels
/// `0x14142DC10` picks (`0x14142FFF0`, `0x14142EBE0`; `0x141436420`,
/// `0x141435400`). H2AMP's routines rendered the same 154 hashes for all
/// 77 bank presets. Then a Matrix preset that leaves the LFE out
/// (`4223801333`: the LFE plane zeroed, kernels `0x141431380` and
/// `0x141435400` on seven planes).
#[test]
fn the_surround_kernels_render_the_native_returns() {
    for (p, &(id, h51, h71)) in PRESETS.iter().zip(&SURROUND_PRESETS) {
        assert_eq!(p.id, id);
        let blob = unhex(p.block);
        assert_eq!(digest(&surround_render(&blob, ReturnLayout::Surround51)), h51, "{id} 5.1");
        assert_eq!(digest(&surround_render(&blob, ReturnLayout::Surround71)), h71, "{id} 7.1");
    }
    let blob = unhex("cdcccc3e6666a64010000000000000000000e8c10ad7233d0000000000");
    let out = surround_render(&blob, ReturnLayout::Surround51);
    assert!(out[5 * 8_192..].iter().all(|&v| v == 0.0), "the LFE plane is zeroed");
    assert_eq!(digest(&out), "e446515c2c71339b", "4223801333 5.1");
    assert_eq!(digest(&surround_render(&blob, ReturnLayout::Surround71)), "56244b188b6bf268", "4223801333 7.1");
}

/// [`PRESETS`]' 5.1 and 7.1 hashes ([`surround_render`]).
const SURROUND_PRESETS: [(u32, &str, &str); 8] = [
    (1_762_182_865, "058d52f97d71cc8c", "5d57bfe2722ffbad"),
    (2_774_004_234, "04f2823eabeaf655", "aa1d8995d6079bba"),
    (579_710_628, "61e3c7c728bf53f5", "c065f2490849c68a"),
    (632_662_379, "997469e80344a83c", "e59a77885a7fd143"),
    (3_358_449_491, "481e54961361d948", "05a4de8d4363a815"),
    (1_779_105_057, "fddab2a71a866eb2", "fe8b2e0ebb83b69f"),
    (204_348_560, "01da63009a783425", "c7f9a2c41cf72b50"),
    (194_430_279, "88d774a0ab23e0a1", "8fdfb0cfa8e15f9f"),
];

/// Every bank preset's 5.1 and 7.1 hashes ([`surround_render`]), checked by
/// [`the_banks_aux_reverbs_render_the_native_returns`].
const BANK_SURROUND: [(u32, &str, &str); 77] = [
    (194430279, "88d774a0ab23e0a1", "8fdfb0cfa8e15f9f"),
    (579710628, "61e3c7c728bf53f5", "c065f2490849c68a"),
    (849712246, "ec18af6e70921a63", "8d0eed8073dc0a28"),
    (897956832, "2a760c5900a1ee98", "65735ddf1dbd3f41"),
    (1385721971, "858d38ccd058e7ae", "2c6ae93c3f5d64e6"),
    (1420435016, "659bf7046b2b0959", "237fdf08d75d55c0"),
    (1762182865, "058d52f97d71cc8c", "5d57bfe2722ffbad"),
    (2181512200, "25be6290ef0c35b1", "d40e466470d04e4f"),
    (2428421133, "0cfce57deb1fcad6", "d282c8ebc8b6053c"),
    (2470890700, "f51b6716a3715da1", "66b0de7dd4a0f019"),
    (2678169269, "c4598b89922a3ae3", "68e1147f9f1ff483"),
    (2774004234, "04f2823eabeaf655", "aa1d8995d6079bba"),
    (3591992968, "b2644f47c7099a4f", "e1274fecbd9d8c9a"),
    (3626613389, "0ad9c2dae7e1722b", "a32dee417f8d224b"),
    (4223801333, "e446515c2c71339b", "56244b188b6bf268"),
    (55468854, "2e393e0b6270aa96", "c69cfdab622df4b7"),
    (204348560, "01da63009a783425", "c7f9a2c41cf72b50"),
    (243237646, "e8c0db8938cddfbc", "a2eff52424988602"),
    (308545623, "a0db3700c688f07d", "a0880ab5df80d492"),
    (419791304, "ce6275d0629e0a3c", "a9c960fdd3c9bf2e"),
    (504735727, "2443e19f7c13b2ae", "2bd121285dd03205"),
    (511213239, "77bc66fa346051cd", "eb52265498e7059c"),
    (513909961, "b51c0a42097849c9", "6b4fdc914511e478"),
    (632662379, "997469e80344a83c", "e59a77885a7fd143"),
    (943045935, "23dc8b559cc13ba1", "c0d66615f1fdc25a"),
    (950331144, "095c40988501d8e3", "f9a348565af251e0"),
    (1039746712, "dd8853a12e2946c4", "a692470bcee051d0"),
    (1094293695, "2e393e0b6270aa96", "c69cfdab622df4b7"),
    (1120023984, "736f095a40da595d", "b713a5239c6bf88a"),
    (1174734581, "736f095a40da595d", "b713a5239c6bf88a"),
    (1338231228, "334ad1fd9f9d9f12", "5cb546a6717883b8"),
    (1568478372, "481e54961361d948", "05a4de8d4363a815"),
    (1779105057, "fddab2a71a866eb2", "fe8b2e0ebb83b69f"),
    (1859184191, "fc0fe08616da705d", "fdfb9e1a093aad96"),
    (1912622986, "46a3a878b5b924bb", "5563ccbb7a173d4a"),
    (1919492929, "f244ca9d0d665138", "c9fa25737cbb7dbd"),
    (1976934139, "fba47d0b6635111a", "85e1088f0fa6dd52"),
    (1987552062, "55056499d33cf1c2", "45a657d4068781cf"),
    (2031312986, "a0db3700c688f07d", "a0880ab5df80d492"),
    (2146036289, "051e449cb6b3875a", "3a191e1771981747"),
    (2150513834, "91c927988c0add1d", "b13d53cb2bdfe13b"),
    (2207902550, "e18ebe7bb0450e94", "9e0bd43365004377"),
    (2240977375, "01524b4a2254e2cd", "d0a212562cfd231b"),
    (2301402382, "b8fd08938f547573", "9980174026d18c89"),
    (2357979263, "c774d91f7d61397f", "95d17d9087de9bf7"),
    (2376545619, "391934432922be92", "c0204f42e66ef242"),
    (2508418657, "a66bc480cd2f5087", "c099ea7a3c67dabf"),
    (2608226927, "f625454fc9022e1a", "e78c00af9ccf57ee"),
    (2639913514, "ca1b992eb29b2b3a", "03cfcf69fc9b31d2"),
    (2687564599, "5ef990a16a1acf98", "bb67fa727d179688"),
    (2709515428, "4f68518b9ede1a9c", "6a620a7901657a1c"),
    (2745517781, "34114787584dea89", "f4cca775f90d5018"),
    (2755417708, "60496a063d93e704", "748ba7d5c830d406"),
    (2794283347, "334ad1fd9f9d9f12", "5cb546a6717883b8"),
    (2941706129, "234df9541371ea0f", "6afd49bb4ac30877"),
    (3058378814, "acf1329ecd4f98a8", "36168e63e3d13bc3"),
    (3105108016, "fc0fe08616da705d", "fdfb9e1a093aad96"),
    (3241242238, "7a28a53f6de05e20", "695b4cd8e4a98ff4"),
    (3345737666, "e1765368def2b7a6", "c95f5837a9b34a07"),
    (3358449491, "481e54961361d948", "05a4de8d4363a815"),
    (3377378141, "ca1b992eb29b2b3a", "03cfcf69fc9b31d2"),
    (3474677773, "23dc8b559cc13ba1", "c0d66615f1fdc25a"),
    (3562401382, "adec041685de1331", "3dc544fab6fb1ce3"),
    (3603510286, "b1f5b8a9214a5310", "e0445843a8ad1a4a"),
    (3615210340, "9d7e2c2e4a92355c", "f377053231540c9e"),
    (3667255402, "997469e80344a83c", "e59a77885a7fd143"),
    (3729232365, "51d0d9885611e5c2", "5960bfa0be3a98b9"),
    (3841024088, "b1f5b8a9214a5310", "e0445843a8ad1a4a"),
    (3913931133, "696ecc58c834081e", "f90dddc8ca533b29"),
    (3982115576, "60496a063d93e704", "748ba7d5c830d406"),
    (4046204030, "f0ec79434a739069", "a32979ceb8e4633b"),
    (4078223070, "e66ef22d61d2fdb0", "8f5d1115a6a8bb2d"),
    (4109130869, "b8fd08938f547573", "9980174026d18c89"),
    (4137544809, "92120c83c5d72fdb", "230e87ef04a80f88"),
    (4163625097, "062413905c88ae58", "23a3bc1319b4f481"),
    (4231989006, "ca8507a798c680bd", "ed9751cc5ebba84a"),
    (4259286322, "19daf2cef5132c78", "abcfac5e00434076"),
];

/// On a 5.1 or 7.1 output a session slot holding a Wwise aux bus runs the
/// game's surround instance (the bus inherits the device's mask): an
/// impulse sent at its own level on the left returns what the native
/// `0x3F` / `0x63F` instance returns for it on its left plane, each plane
/// on its speaker in the sink's order (`0x14141CBC0`: the LFE plane
/// fourth); on quad the 5.1 planes with the center folded onto the fronts.
#[test]
fn a_surround_world_slot_runs_the_game_layout() {
    use crate::mix::layout::OutputLayout;
    use crate::mix::reverb::{OwnSendTarget, RoomSlotParams, WorldReverb, native_layout};
    let blob = unhex(PRESETS[1].block);
    let params = AuxReverbParams::from_block(fx_plugin::MATRIX_REVERB, &blob).expect("params");
    let room = blam_sim::sound::sound_commands::RoomParams {
        environment: "wwise aux bus 7 (Matrix Reverb)".to_owned(),
        room_db: 0.0,
        room_hf_db: 0.0,
        decay_time_s: 1.2,
        decay_hf_ratio: 1.0,
        reflections_db: 0.0,
        reflections_delay_s: 0.0,
        reverb_db: 0.0,
        reverb_delay_s: 0.0,
        diffusion: 1.0,
        density: 1.0,
        hf_reference_hz: 5000.0,
        transition_ms: 0.0,
    };
    // Output speaker ← native plane (5.1: L R C LFE BL BR from planes 0 1 2 5 3 4).
    for (layout, from) in [(OutputLayout::Surround51, &[0usize, 1, 2, 5, 3, 4][..]), (OutputLayout::Surround71, &[0, 1, 2, 7, 3, 4, 5, 6][..]), (OutputLayout::Quad, &[0, 1, 3, 4][..])] {
        let planes = native_layout(layout);
        let mut world = WorldReverb::new();
        world.set_layout(layout);
        world.set_rooms(&[RoomSlotParams { room: room.clone(), weight: 1.0, directional: None, effect: Some(params.clone()) }]);
        let (frames, ch) = (1_024, layout.channels());
        let mut out = Vec::new();
        for block in 0..2 {
            let slot = world.slot_holding("wwise aux bus 7 (Matrix Reverb)").expect("a slot");
            if block == 0 {
                world.own_send_mut(OwnSendTarget::Slot(slot), frames).expect("own")[0] = 1.0;
            }
            let mut buf = vec![0.0f32; frames * ch];
            world.process(&vec![0.0; frames * 2], &mut buf, frames);
            out.extend(buf);
        }
        let mut inputs = vec![vec![0.0f32; 2_048]; planes.channels()];
        inputs[0][0] = 1.0;
        let native = render(&mut instance(&blob, planes, true), &inputs, 1_024);
        let plane = |p: usize, i: usize| native[p * 2_048 + i];
        for i in 0..2_048 {
            for (speaker, &p) in from.iter().enumerate() {
                let want = if layout == OutputLayout::Quad && speaker < 2 { plane(p, i) + plane(2, i) * crate::mix::pan::FOLD_K } else { plane(p, i) };
                assert_eq!(out[i * ch + speaker].to_bits(), want.to_bits(), "{layout:?} frame {i} speaker {speaker}");
            }
        }
        assert!(out.iter().any(|&v| v != 0.0), "{layout:?}");
        if layout != OutputLayout::Quad {
            assert!((0..2_048).any(|i| out[i * ch + 4] != 0.0), "{layout:?}: the back pair rings");
        }
    }
}

// ---------------------------------------------------------------------------
// Parameter changes between process calls, and tone curves 3–6.
//
// The research harness (`verify_reverb_live.py`, beside `verify_reverb.py`: the same
// Unicorn machine with the plug-ins' parameter writes `0x14145B200` and
// `0x14142D320` added) loads a block, then before chosen process calls
// writes parameters by id into the native parameter object, so the native
// process call runs its own change path (`0x14145CD70` and `0x141460920`;
// Matrix `0x14142D700` → `0x14142DC10`). Outputs are hashed as above (planes
// one after another). `halo4_tag_test` and `halo2a_tag_test` gave
// identical hashes for every case.
//
// Inputs: mono, the harness noise seed 12,345, 8,192 frames; stereo, seeds
// 7 and 99, 4,096 frames; 5.1, seeds 7, 99, 103, 104, 105, 106, 4,096 frames.
// ---------------------------------------------------------------------------

const fn fl(v: f32) -> [u8; 4] {
    v.to_le_bytes()
}

const fn int(v: u32) -> [u8; 4] {
    v.to_le_bytes()
}

const fn switch(on: bool) -> [u8; 4] {
    [on as u8, 0, 0, 0]
}

impl Instance {
    fn set_param(&mut self, id: u16, value: [u8; 4]) {
        match self {
            Instance::Matrix(m) => {
                assert!(m.set_param(id, value), "matrix id {id}");
            }
            Instance::Room(r) => {
                r.set_param(id, value);
            }
        }
    }
}

/// Parameter writes by call: `(k, writes)` made before call `k`, each
/// write a parameter id and its little-endian value.
type ParamChanges<'a> = &'a [(usize, &'a [(u16, [u8; 4])])];

/// [`render`] with `changes[k]`'s parameter writes made before call `k`.
fn render_live(inst: &mut Instance, inputs: &[Vec<f32>], call: usize, changes: ParamChanges<'_>) -> Vec<f32> {
    let n = inputs[0].len();
    let mut out = vec![Vec::with_capacity(n); inputs.len()];
    let mut at = 0;
    let mut k = 0;
    while at < n {
        for &(when, writes) in changes {
            if when == k {
                for &(id, value) in writes {
                    inst.set_param(id, value);
                }
            }
        }
        let size = call.min(n - at);
        let mut planes: Vec<f32> = inputs.iter().flat_map(|p| p[at..at + size].iter().copied()).collect();
        match inst {
            Instance::Matrix(m) => m.process(&mut planes, size),
            Instance::Room(r) => r.process(&mut planes, size),
        }
        for (c, o) in out.iter_mut().enumerate() {
            o.extend_from_slice(&planes[c * size..(c + 1) * size]);
        }
        at += size;
        k += 1;
    }
    out.concat()
}

/// The harness's inputs for a layout.
fn live_inputs(layout: ReturnLayout) -> Vec<Vec<f32>> {
    match layout {
        ReturnLayout::Mono => vec![noise(8_192, 12_345)],
        _ => (0..layout.channels()).map(|c| noise(4_096, [7, 99, 103, 104, 105, 106, 107, 108][c])).collect(),
    }
}

/// One parameter-change case: a preset (an index into [`PRESETS`]), the
/// instance, the call size, the writes, and the native output's hash, first
/// nonzero sample and its bits.
struct LiveCase {
    name: &'static str,
    preset: usize,
    layout: ReturnLayout,
    aux: bool,
    call: usize,
    changes: ParamChanges<'static>,
    want: (&'static str, usize, u32),
}

const LIVE: [LiveCase; 16] = [
    // The game's own RTPC targets (two Halo 4 RoomVerb share sets drive
    // 61 and 62): early and late levels ramp over the next chunk; 1,024-frame
    // calls, so the ramp is the first of four chunks.
    LiveCase { name: "rv_levels_mono", preset: 4, layout: ReturnLayout::Mono, aux: true, call: 1_024, changes: &[(2, &[(62, fl(-6.0))]), (4, &[(61, fl(-12.0))]), (6, &[(62, fl(0.5)), (61, fl(-1.0))])], want: ("188bd780ce36a32f", 888, 0x3c6d9004) },
    // Width (16) with the levels: the width ramps from the last call's.
    LiveCase { name: "rv_levels_stereo", preset: 4, layout: ReturnLayout::Stereo, aux: true, call: 512, changes: &[(2, &[(16, fl(60.0)), (62, fl(-3.0))]), (5, &[(61, fl(-20.0))]), (6, &[(16, fl(0.0))])], want: ("2bd102554afaee5d", 888, 0x3cfe3ade) },
    // Decay and HF damping: the units' line filters, histories kept.
    LiveCase { name: "rv_decay_hf", preset: 3, layout: ReturnLayout::Mono, aux: true, call: 1_024, changes: &[(3, &[(10, fl(0.6)), (11, fl(2.0))])], want: ("9b1134d14e3d0e08", 4, 0x39422590) },
    // Diffusion: the all-pass gains.
    LiveCase { name: "rv_diffusion", preset: 3, layout: ReturnLayout::Mono, aux: true, call: 1_024, changes: &[(3, &[(15, fl(90.0))]), (5, &[(15, fl(10.0))])], want: ("b9a085d4f6be136a", 4, 0x39422590) },
    // A tone filter's gain, frequency and Q: its coefficients, history kept.
    LiveCase { name: "rv_tone_smooth", preset: 5, layout: ReturnLayout::Mono, aux: true, call: 1_024, changes: &[(2, &[(23, fl(6.0)), (24, fl(500.0))]), (4, &[(33, fl(-9.0)), (34, fl(4_000.0)), (35, fl(2.0))])], want: ("975758dc23978cee", 4, 0x3ad0f2b0) },
    // Reverb pre-delay, room size, pattern, pre-delay off: rebuilt, cleared.
    LiveCase { name: "rv_struct_delays", preset: 3, layout: ReturnLayout::Mono, aux: true, call: 512, changes: &[(2, &[(1, fl(40.0))]), (4, &[(2, fl(30.0))]), (6, &[(0, int(5))]), (9, &[(1, fl(0.0))])], want: ("5e5c2471f0317e45", 4, 0x39422590) },
    // Density, room shape, unit count: the units rebuilt.
    LiveCase { name: "rv_struct_units", preset: 3, layout: ReturnLayout::Mono, aux: true, call: 512, changes: &[(2, &[(12, fl(30.0))]), (5, &[(13, fl(80.0))]), (8, &[(14, int(4))])], want: ("763bd69c08b2d501", 4, 0x39422590) },
    // Early reflections off, then on again.
    LiveCase { name: "rv_struct_er", preset: 3, layout: ReturnLayout::Mono, aux: true, call: 512, changes: &[(2, &[(4, switch(false))]), (5, &[(4, switch(true))])], want: ("d737b3eee25ba4fe", 4, 0x39422590) },
    // A curve, a position, tone off, tone on with another curve.
    LiveCase { name: "rv_struct_tone", preset: 5, layout: ReturnLayout::Mono, aux: true, call: 512, changes: &[(2, &[(22, int(1))]), (4, &[(21, int(1))]), (6, &[(20, switch(false))]), (8, &[(20, switch(true)), (31, int(2))])], want: ("552d6786585d6658", 4, 0x3ad0f2b0) },
    // An ordinary instance's dry level ramps like the others.
    LiveCase { name: "rv_insert_dry", preset: 3, layout: ReturnLayout::Mono, aux: false, call: 1_024, changes: &[(2, &[(60, fl(-6.0))]), (3, &[(60, fl(-20.0))])], want: ("e6714c04ff38b957", 0, 0x3e1ee0b0) },
    // 5.1: the speaker levels ramp per chunk, the front-back delay is
    // rebuilt, the width ramps.
    LiveCase {
        name: "rv_surround",
        preset: 4,
        layout: ReturnLayout::Surround51,
        aux: true,
        call: 1_024,
        changes: &[(2, &[(50, fl(-3.0)), (51, fl(-9.0)), (52, fl(-6.0)), (53, fl(-12.0))]), (4, &[(3, fl(25.0))]), (5, &[(16, fl(30.0))])],
        want: ("58c86e892678e4be", 888, 0x3d5dbdd0),
    },
    // Matrix: the wet level ramps across the whole call; decay and HF
    // ratio recompute the coefficients.
    LiveCase { name: "mx_levels_mono", preset: 0, layout: ReturnLayout::Mono, aux: true, call: 1_024, changes: &[(2, &[(4, fl(-6.0))]), (5, &[(0, fl(0.5)), (1, fl(2.0))])], want: ("b52530cdcfe13ac8", 653, 0x3cf0a43a) },
    LiveCase { name: "mx_levels_stereo", preset: 0, layout: ReturnLayout::Stereo, aux: true, call: 512, changes: &[(3, &[(4, fl(-10.0))])], want: ("e3ad11bd3520a31a", 653, 0x3db618ef) },
    // Pre-delay, then sixteen lines with a new decay: rebuilt and reset.
    LiveCase { name: "mx_struct", preset: 0, layout: ReturnLayout::Mono, aux: true, call: 1_024, changes: &[(2, &[(5, fl(0.02))]), (4, &[(2, int(16)), (0, fl(1.5))])], want: ("a4f11c92ad342be3", 653, 0x3cf0a43a) },
    // Sixteen lines with the same decay: the coefficients are not
    // recomputed (the eight old lines keep theirs, index for index; the new
    // eight read zero).
    LiveCase { name: "mx_count_only", preset: 0, layout: ReturnLayout::Mono, aux: true, call: 1_024, changes: &[(3, &[(2, int(16))])], want: ("e74f84814b2c9e17", 653, 0x3cf0a43a) },
    LiveCase { name: "mx_insert_dry", preset: 0, layout: ReturnLayout::Mono, aux: false, call: 1_024, changes: &[(2, &[(3, fl(-20.0))]), (4, &[(4, fl(-3.0))])], want: ("9bfd96169280fe07", 0, 0x3d891e14) },
];

/// Every parameter-change case matches the native output bit for bit:
/// the levels' ramps (exercised by no preset at a constant level), the
/// smoothed recomputes and each structural rebuild.
#[test]
fn parameter_changes_between_calls_render_the_native_returns() {
    for c in &LIVE {
        let blob = unhex(PRESETS[c.preset].block);
        let out = render_live(&mut instance(&blob, c.layout, c.aux), &live_inputs(c.layout), c.call, c.changes);
        let first = out.iter().position(|&v| v != 0.0).expect("a return");
        assert_eq!((digest(&out).as_str(), first, out[first].to_bits()), c.want, "{}", c.name);
    }
}

/// Loading the same RoomVerb block again (both flags set, nothing
/// different) changes nothing: `0x14145CD70` and `0x141460920` compare, so a
/// running instance keeps every history. (A Matrix Reverb block load sets
/// its structural flag, and `0x14142D700` rebuilds and resets the network
/// on it, whatever changed.)
#[test]
fn reloading_the_same_block_keeps_the_output() {
    for p in [&PRESETS[3], &PRESETS[5]] {
        let blob = unhex(p.block);
        let inputs = live_inputs(ReturnLayout::Stereo);
        let plain = render(&mut instance(&blob, ReturnLayout::Stereo, true), &inputs, 512);
        let mut inst = instance(&blob, ReturnLayout::Stereo, true);
        let mut out = Vec::new();
        for k in 0..8 {
            if k % 2 == 1 {
                match &mut inst {
                    Instance::Matrix(m) => m.set_params(&MatrixReverbParams::parse(&blob).expect("block")),
                    Instance::Room(r) => r.set_params(&RoomVerbParams::parse(&blob).expect("block")),
                }
            }
            let mut planes: Vec<f32> = inputs.iter().flat_map(|c| c[k * 512..(k + 1) * 512].iter().copied()).collect();
            match &mut inst {
                Instance::Matrix(m) => m.process(&mut planes, 512),
                Instance::Room(r) => r.process(&mut planes, 512),
            }
            out.push(planes);
        }
        let joined: Vec<f32> = (0..2).flat_map(|c| out.iter().flat_map(move |b| b[c * 512..(c + 1) * 512].to_vec())).collect();
        assert_eq!(joined.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), plain.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{}", p.id);
    }
}

/// [`AuxReverb::set_params`] loads a changed block into the running
/// instance (same plug-in) and refuses the other plug-in.
#[test]
fn the_aux_instance_takes_a_changed_block_of_its_own_plugin() {
    let matrix = AuxReverbParams::from_block(fx_plugin::MATRIX_REVERB, &unhex(PRESETS[0].block)).expect("params");
    let room = AuxReverbParams::from_block(fx_plugin::ROOMVERB, &unhex(PRESETS[3].block)).expect("params");
    let mut aux = AuxReverb::new(&matrix, 48_000, ReturnLayout::Stereo).expect("instance");
    assert!(!aux.set_params(&room));
    let AuxReverbParams::Matrix(mut louder) = matrix else { unreachable!() };
    louder.wet_db = -6.0;
    let louder = AuxReverbParams::Matrix(louder);
    assert!(aux.set_params(&louder));
    assert_eq!(aux.params(), &louder);
}

/// Tone curves 3–6 (low-pass, high-pass, band-pass, notch) on synthetic
/// blocks (preset `1779105057` with its three filters re-routed): every
/// instance's coefficients equal the native instance's bit for bit
/// (`+128…+144` after the init), including a frequency past `0.45 × rate`
/// (the designer's limit), and the outputs match.
struct ToneCase {
    block: &'static str,
    /// Each instance's position and `[b0, b1, b2, −a1, −a2]` bits.
    coefficients: &'static [(u32, [u32; 5])],
    impulse: (&'static str, usize, u32),
    noise: &'static str,
    stereo_noise: &'static str,
}

const TONE_CURVES: [ToneCase; 3] = [
    // Low-pass 2 kHz on the input, high-pass 200 Hz after diffusion,
    // band-pass 1 kHz on the reflections.
    ToneCase {
        block: "00000040333373400000944200001b43000000000000fa443333333f00000000000048430000803f0000000000007a44000000400000000000000000000000000000c0c200000000000040c00000c0c0010a00000000000c4200002c42000080400000c842000028421000000001030000000300000002000000040000000100000005000000000000000000c0c2000000410000484200000040cdcccc3dcdcc4c3f00008442000070410000a040000020420000c84200004842",
        coefficients: &[(3, [1013707782, 1022096390, 1013707782, 1070663147, 3207645974]), (2, [1065045492, 3220917748, 1065045492, 1073431278, 3212227062]), (1, [1023504231, 0, 3170987879, 1073072663, 3211776531]), (1, [1023504231, 0, 3170987879, 1073072663, 3211776531])],
        impulse: ("c5624b45a19d9b53", 4, 914557376),
        noise: "c16f9aa770004373",
        stereo_noise: "d5c2b4c3a5d9e866",
    },
    // Notch 1 kHz Q 4 on the input, band-pass 3 kHz Q .5 after diffusion,
    // low-pass at 30 kHz (limited to 21.6 kHz) on the reflections.
    ToneCase {
        block: "00000040333373400000944200001b430000000000007a44000080400000000000803b450000003f000000000060ea460000803f0000000000000000000000000000c0c200000000000040c00000c0c0010a00000000000c4200002c42000080400000c842000028421000000001030000000600000002000000050000000100000003000000000000000000c0c2000000410000484200000040cdcccc3dcdcc4c3f00008442000070410000a040000020420000c84200004842",
        coefficients: &[(3, [1065083876, 3220814905, 1065083876, 1073331257, 3212298185]), (2, [1049474207, 0, 3196957855, 1068174785, 3202651841]), (1, [1062007714, 1070396322, 1062007714, 3217543028, 3206819745]), (1, [1062007714, 1070396322, 1062007714, 3217543028, 3206819745])],
        impulse: ("6fe95776200d7367", 4, 1004372240),
        noise: "e3c820941fe089a0",
        stereo_noise: "392dfef9df222e1e",
    },
    // High-pass at 25 kHz (limited) on the reflections, notch 8 kHz Q .2
    // after diffusion, low-pass 50 Hz on the input.
    ToneCase {
        block: "00000040333373400000944200001b43000000000050c3460000803f000000000000fa45cdcc4c3e00000000000048426666663f0000000000000000000000000000c0c200000000000040c00000c0c0010a00000000000c4200002c42000080400000c842000028421000000001010000000400000002000000060000000300000003000000000000000000c0c2000000410000484200000040cdcccc3dcdcc4c3f00008442000070410000a040000020420000c84200004842",
        coefficients: &[(1, [1017415122, 3173287378, 1017415122, 3217543027, 3206819744]), (1, [1017415122, 3173287378, 1017415122, 3217543027, 3206819744]), (2, [1050788895, 3198272542, 1050788895, 1050788894, 1052538817]), (3, [926078885, 934467493, 926078885, 1073664180, 3212682291])],
        impulse: ("f7f7eb73690fd15c", 4, 821853584),
        noise: "06b1657d30517eed",
        stereo_noise: "d3fc67d7f90fc02e",
    },
];

#[test]
fn tone_curves_three_to_six_match_the_native_designer_and_output() {
    for (i, c) in TONE_CURVES.iter().enumerate() {
        let blob = unhex(c.block);
        let params = RoomVerbParams::parse(&blob).expect("block");
        let verb = RoomVerb::new(&params, 48_000, ReturnLayout::Mono, true).expect("instance");
        assert_eq!(verb.tone_coefficients(), c.coefficients.to_vec(), "case {i} coefficients");
        let mono = render(&mut Instance::Room(Box::new(verb)), &[impulse(12_288, 1.0)], 256);
        let first = mono.iter().position(|&v| v != 0.0).expect("a return");
        assert_eq!((digest(&mono).as_str(), first, mono[first].to_bits()), c.impulse, "case {i} impulse");
        assert_eq!(digest(&render(&mut instance(&blob, ReturnLayout::Mono, true), &[noise(8_192, 12_345)], 1_024)), c.noise, "case {i} noise");
        assert_eq!(digest(&render(&mut instance(&blob, ReturnLayout::Stereo, true), &[noise(4_096, 7), noise(4_096, 99)], 512)), c.stereo_noise, "case {i} stereo noise");
    }
}

/// An unknown curve: the native divides by a zero `a0` and its return is
/// NaN from the first nonzero sample (measured: curve 7 on the input, every
/// coefficient NaN); the port leaves that filter out instead, so the
/// instance renders as with the filter's position empty.
#[test]
fn an_unknown_tone_curve_filters_nothing() {
    let mut blob = unhex(TONE_CURVES[0].block);
    blob[114..118].copy_from_slice(&7u32.to_le_bytes());
    let mut empty = blob.clone();
    empty[110..114].copy_from_slice(&0u32.to_le_bytes());
    let with = render(&mut instance(&blob, ReturnLayout::Mono, true), &[impulse(4_096, 1.0)], 256);
    let without = render(&mut instance(&empty, ReturnLayout::Mono, true), &[impulse(4_096, 1.0)], 256);
    assert!(with.iter().all(|v| v.is_finite()));
    assert_eq!(with.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), without.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}
