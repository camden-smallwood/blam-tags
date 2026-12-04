//! Hand-written wrappers.
//!
//! Everything here exists because it cannot be generated: the `api` facade
//! types borrow from the `TagFile` that owns them, and `TagFieldData` is a
//! 57-variant enum whose Python shape is a design decision rather than a
//! mechanical translation.
//!
//! The generator still knows about these types — the policy marks them
//! `manual`, which registers them so generated code can name `PyTagFile` in
//! its signatures, while leaving the definitions here.

mod handles;
mod value;

pub use handles::{
    PyTagArray, PyTagBlock, PyTagBlockElement, PyTagField, PyTagFile, PyTagFunction, PyTagOptions,
    PyTagResource, PyTagStruct,
};

use pyo3::prelude::*;

/// A class constant that hands out a fresh value on every access.
///
/// The math wrappers are mutable, and a plain `#[classattr]` is one object
/// stored in the type's dict: `q = RealQuaternion.IDENTITY; q.w = 0.5` changed
/// `IDENTITY` for everything else in the process, including values later
/// written into tags. Stored as the class attribute instead, this descriptor's
/// `__get__` builds a new object each time, so `RealVector3d.ZERO` reads the
/// same as before and can be changed without changing the constant.
#[pyclass(frozen, name = "_FreshConstant", module = "blam_tags")]
pub struct FreshConstant {
    make: fn(Python<'_>) -> PyResult<Py<pyo3::types::PyAny>>,
}

impl FreshConstant {
    pub fn new(make: fn(Python<'_>) -> PyResult<Py<pyo3::types::PyAny>>) -> Self {
        Self { make }
    }
}

#[pymethods]
impl FreshConstant {
    fn __get__(
        &self,
        py: Python<'_>,
        _instance: Option<Py<pyo3::types::PyAny>>,
        _owner: Option<Py<pyo3::types::PyAny>>,
    ) -> PyResult<Py<pyo3::types::PyAny>> {
        (self.make)(py)
    }
}

/// Register the hand-written classes on the extension module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTagFile>()?;
    m.add_class::<PyTagStruct>()?;
    m.add_class::<PyTagField>()?;
    m.add_class::<PyTagBlock>()?;
    m.add_class::<PyTagArray>()?;
    m.add_class::<PyTagResource>()?;
    m.add_class::<PyTagOptions>()?;
    m.add_class::<PyTagFunction>()?;
    m.add_class::<PyTagBlockElement>()?;
    Ok(())
}
