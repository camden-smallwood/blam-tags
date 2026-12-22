//! Errors, and wgpu's errors caught in an error scope: inside winit an
//! uncaptured one aborts the process.

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer::block_on;

/// Why no device was made.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg(any(test, feature = "test-support"))]
pub enum GpuError {
    /// No adapter answered `request_adapter` (macOS has no software
    /// adapter).
    NoAdapter,
    /// The adapter refused the device request.
    Device(String),
}

#[cfg(any(test, feature = "test-support"))]
impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoAdapter => f.write_str("no wgpu adapter"),
            Self::Device(why) => write!(f, "the adapter refused a device: {why}"),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl std::error::Error for GpuError {}

/// Why a GPU object was not made. A creation that ran out of memory is not
/// a missing thing: caches keep the two apart and try again after a trim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CreateError {
    /// The device had no memory for it.
    OutOfMemory,
    /// wgpu refused it, for good: asked again, it is refused again.
    Invalid(String),
}

impl std::fmt::Display for CreateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfMemory => f.write_str("the GPU is out of memory"),
            Self::Invalid(why) => write!(f, "wgpu refused it: {why}"),
        }
    }
}

impl std::error::Error for CreateError {}

/// Make GPU objects with `make`, no error of it reaching the uncaptured
/// handler. Error scopes are per thread, so `make` creates on the calling
/// thread only.
///
/// Memory is asked first: an object that found no memory is invalid, and
/// whatever `make` then does with it is refused too, which says nothing
/// about the object itself.
pub fn create<T>(gpu: &Gpu, make: impl FnOnce() -> T) -> Result<T, CreateError> {
    let memory = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let internal = gpu.device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = make();
    let validation = block_on(validation.pop());
    let internal = block_on(internal.pop());
    if block_on(memory.pop()).is_some() {
        return Err(CreateError::OutOfMemory);
    }
    match validation.or(internal) {
        Some(error) => Err(CreateError::Invalid(error.to_string())),
        None => Ok(value),
    }
}

/// Run `f` in a validation error scope; the first validation error, if any.
///
/// Scopes are per thread (`Device::push_error_scope`), so this catches only
/// what `f` does on the calling thread; pipeline workers open their own.
/// Out-of-memory errors are caught too, in an outer scope, so neither reaches
/// the uncaptured handler (which aborts inside winit).
pub fn with_error_scope<T>(gpu: &Gpu, f: impl FnOnce() -> T) -> Result<T, wgpu::Error> {
    let memory = gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let validation = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let value = f();
    let validation = block_on(validation.pop());
    let memory = block_on(memory.pop());
    match validation.or(memory) {
        Some(error) => Err(error),
        None => Ok(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What wgpu refuses comes back as `Invalid` with its reason, what it
    /// makes comes back itself, and neither is taken for a lack of memory.
    #[test]
    fn a_refused_object_is_invalid_and_not_out_of_memory() {
        let Some(gpu) = crate::harness::device::gpu_for("a_refused_object_is_invalid_and_not_out_of_memory") else { return };
        let buffer = |usage| {
            create(gpu, || gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("create"), size: 16, usage, mapped_at_creation: false }))
        };
        assert_eq!(buffer(wgpu::BufferUsages::VERTEX).expect("a plain buffer").size(), 16);
        let refused = buffer(wgpu::BufferUsages::empty()).expect_err("a buffer with no use");
        assert!(matches!(&refused, CreateError::Invalid(why) if !why.is_empty()), "{refused:?}");
    }
}
