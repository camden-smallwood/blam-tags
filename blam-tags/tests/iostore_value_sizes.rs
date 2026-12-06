//! How big a decoded IoStore property value is, and which variant sets it.
//!
//! `NativeStruct::Mat4d` is boxed and `Mat4f` (sixty-four bytes inline) is
//! not, so whether boxing `Mat4f` would shrink `NativeStruct`, and through
//! `PropValue::Native` every decoded property, depends on the next largest
//! payload. This prints the enum sizes beside the payload sizes that compete
//! for the largest variant, so one run answers it:
//!
//!   cargo test --release -p blam-tags --features iostore --test iostore_value_sizes -- --nocapture
//!
//! A measurement, not a gate: it asserts only that the sizes are what the
//! types say (the enum is at least its largest inline payload).
#![cfg(feature = "iostore")]

use std::mem::size_of;

use blam_tags::iostore::object::hand_written::HandWritten;
use blam_tags::iostore::object::native::{NativeStruct, PerPlatformValue};
use blam_tags::iostore::object::value::{FName, FStr, PropValue, PropertyBlock, SoftObjectPath};

#[test]
fn prints_native_struct_and_prop_value_sizes() {
    // The inline payloads of NativeStruct's widest variants, largest first.
    let mat4f = size_of::<[f32; 16]>();
    let box3d = size_of::<([f64; 3], [f64; 3], u8)>();
    let two_vec3d = size_of::<[f64; 6]>();
    let ints = size_of::<Vec<i64>>();
    let rich_curve_key = size_of::<(u8, u8, u8, [f32; 6])>();
    let per_platform = size_of::<(bool, PerPlatformValue)>();
    let native = size_of::<NativeStruct>();
    let prop = size_of::<PropValue>();
    println!("size_of::<NativeStruct>() = {native}");
    println!("size_of::<PropValue>() = {prop}");
    println!("payload [f32; 16] (Mat4f, inline) = {mat4f}");
    println!("payload Box3d (min, max, is_valid) = {box3d}");
    println!("payload [f64; 6] (TwoVec3d) = {two_vec3d}");
    println!("payload Vec<i64> (Ints) = {ints}");
    println!("payload RichCurveKey = {rich_curve_key}");
    println!("payload PerPlatform = {per_platform}");
    println!("size_of::<HandWritten>() = {}", size_of::<HandWritten>());
    println!("size_of::<PropertyBlock>() = {}", size_of::<PropertyBlock>());
    println!("size_of::<SoftObjectPath>() = {}", size_of::<SoftObjectPath>());
    println!("size_of::<FName>() = {}", size_of::<FName>());
    println!("size_of::<FStr>() = {}", size_of::<FStr>());
    // Without Mat4f inline, the widest NativeStruct payload is the next one.
    let next = box3d.max(two_vec3d).max(ints).max(rich_curve_key).max(per_platform);
    println!("widest NativeStruct payload besides Mat4f = {next}");
    assert!(native >= mat4f, "NativeStruct holds Mat4f inline");
    assert!(prop >= native, "PropValue holds NativeStruct inline");
}
