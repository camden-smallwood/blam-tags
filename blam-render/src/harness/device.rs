//! A windowless [`Gpu`](crate::rasterizer::Gpu) for tests,
//! one per test thread or shared. Owned by B-1.
//!
//! One device is shared by every test in the binary: the first costs 13–17
//! ms, and 8 threads sharing one device read back the same hashes as 8
//! devices (research 3 section 6). Error scopes are per thread, so tests
//! running at once don't catch each other's errors.

use std::sync::OnceLock;

use crate::rasterizer::Gpu;

static GPU: OnceLock<Option<Gpu>> = OnceLock::new();

/// The shared windowless device, or `None` (printed) when this machine has
/// no adapter.
pub fn gpu() -> Option<&'static Gpu> {
    GPU.get_or_init(|| match Gpu::windowless() {
        Ok(gpu) => {
            eprintln!(
                "windowless adapter: {} ({:?}, {:?}), key {}",
                gpu.info.name,
                gpu.info.backend,
                gpu.info.device_type,
                gpu.adapter_key()
            );
            Some(gpu)
        }
        Err(error) => {
            eprintln!("no windowless adapter: {error}");
            None
        }
    })
    .as_ref()
}

/// The shared device for test `name`, or `None` after printing that it
/// skipped.
pub fn gpu_for(name: &str) -> Option<&'static Gpu> {
    // GL-P2's toggle: `BABOON_P2_OLD_TEXTURE_WAIT` gives this test's thread
    // POP-IN's old texture wait (`executor::OLD_TEXTURE_WAIT`).
    if std::env::var_os("BABOON_P2_OLD_TEXTURE_WAIT").is_some() {
        crate::render::render::OLD_TEXTURE_WAIT.set(true);
    }
    let gpu = gpu();
    if gpu.is_none() {
        eprintln!("{name}: skipped, no adapter");
    }
    gpu
}

/// A device of the test's own, not the shared one, for test `name`: for a
/// test that loses it ([`lose_device`]) or draws on two devices. `None`
/// after printing that it skipped.
pub fn own_gpu_for(name: &str) -> Option<Gpu> {
    match Gpu::windowless() {
        Ok(gpu) => Some(gpu),
        Err(error) => {
            eprintln!("{name}: skipped, no adapter ({error})");
            None
        }
    }
}

/// What [`lose_device`] heard from a device after it was lost.
#[derive(Default)]
pub struct LostDevice {
    /// Set by the device's lost callback.
    pub lost: std::sync::atomic::AtomicBool,
    /// Errors the device raised that no error scope caught.
    pub uncaptured: std::sync::atomic::AtomicUsize,
}

/// Lose `gpu`'s device as a real loss leaves it: destroyed
/// (`Device::destroy`, which makes every later call on it fail as a lost
/// device's do) and polled, which runs its lost callback. Its uncaptured
/// errors are counted and let go of, as the app's painter lets them go while
/// it makes a new device (wgpu's default handler panics on them: a write to
/// a buffer made after the loss is a validation error).
///
/// Only for a device of the test's own ([`own_gpu_for`]): the shared one
/// would be lost for every test after.
pub fn lose_device(gpu: &Gpu) -> std::sync::Arc<LostDevice> {
    use std::sync::atomic::Ordering;
    let heard = std::sync::Arc::new(LostDevice::default());
    let errors = std::sync::Arc::clone(&heard);
    gpu.device.on_uncaptured_error(std::sync::Arc::new(move |error| {
        eprintln!("lost device's uncaptured error: {error}");
        errors.uncaptured.fetch_add(1, Ordering::Relaxed);
    }));
    let lost = std::sync::Arc::clone(&heard);
    gpu.device.set_device_lost_callback(move |reason, message| {
        eprintln!("device lost ({reason:?}): {message}");
        lost.lost.store(true, Ordering::Release);
    });
    gpu.device.destroy();
    let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(5)) });
    assert!(heard.lost.load(Ordering::Acquire), "the destroyed device's lost callback ran at the poll");
    heard
}
