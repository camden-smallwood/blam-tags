#![no_main]
//! Any byte string must parse to `Ok` or `Err`, never a panic.
//!
//! The bounded, deterministic version of this lives in
//! `blam-tags/tests/ce_iostore_fuzz.rs` and runs in CI. This one runs
//! unbounded, needs nightly, and is for a real hunt:
//!
//! ```text
//! cargo +nightly fuzz run read_package
//! ```
use std::io::Cursor;

use blam_tags::iostore::compat::{CE_CONTAINER_HEADER_VERSION as HV, CE_TOC_VERSION as CV};
use blam_tags::iostore::object::unversioned::read_export;
use blam_tags::iostore::package::builder::read_payloads;
use blam_tags::iostore::object::usmap::Usmap;
use blam_tags::iostore::package::zen::FZenPackageHeader;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    // The bundled mappings are parsed once per process; parsing them per input
    // dominated the run.
    // A bundled asset that stops parsing must fail the run, not turn every
    // input into an early return that reports a healthy fuzz.
    let usmap = Usmap::meteorite_shared().expect("the bundled usmap parses");
    let Ok(header) = FZenPackageHeader::deserialize(&mut Cursor::new(data), None, CV, HV, None)
    else {
        return;
    };
    let Ok(payloads) = read_payloads(&header, data) else { return };
    let names = header.name_map.copy_raw_names();
    for (i, ex) in header.export_map.iter().enumerate() {
        for class in ["FontFace", "HaloAudioCategory", "WidgetTree", "StaticMeshComponent"] {
            let _ = read_export(&payloads[i], &names, usmap, class, ex.object_flags);
        }
    }
});
