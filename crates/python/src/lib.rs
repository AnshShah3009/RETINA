//! `cv_native._native`: the compiled half of the `cv_native` Python package.
//!
//! One Rust module per Python submodule. `docs/PYTHON.md` has the conventions and
//! the steps for adding a binding.
#![forbid(unsafe_code)]

mod calib;
mod dnn;
pub mod errors;
mod features;
mod fork;
mod geometry;
pub mod helpers;
mod imgproc;
mod imu;
mod io;
mod localization;
mod objdetect;
mod optimize;
mod photo;
mod runtime;
mod sfm;
mod signal;
mod slam;
mod stereo;
mod video;

use pyo3::prelude::*;

/// Add `#[pyfunction]`s to a module, one per line.
macro_rules! functions {
    ($m:expr, $($f:path),+ $(,)?) => {
        $( $m.add_function(pyo3::wrap_pyfunction!($f, $m)?)?; )+
    };
}
pub(crate) use functions;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    submodule(m, "imgproc", imgproc::register)?;
    submodule(m, "features", features::register)?;
    submodule(m, "geometry", geometry::register)?;
    submodule(m, "calib", calib::register)?;
    submodule(m, "slam", slam::register)?;
    submodule(m, "stereo", stereo::register)?;
    submodule(m, "sfm", sfm::register)?;
    submodule(m, "localization", localization::register)?;
    submodule(m, "objdetect", objdetect::register)?;
    submodule(m, "optimize", optimize::register)?;
    submodule(m, "signal", signal::register)?;
    submodule(m, "photo", photo::register)?;
    submodule(m, "video", video::register)?;
    submodule(m, "io", io::register)?;
    submodule(m, "dnn", dnn::register)?;
    submodule(m, "runtime", runtime::register)?;
    Ok(())
}

/// Add `cv_native._native.<name>`.
///
/// The module object is called `cv_native.<name>`, after the package module that
/// re-exports it, so functions report the public path in `__module__`, in
/// tracebacks and to doctest. `from ._native.<name> import *` needs the entry in
/// `sys.modules`, which CPython does not make for a submodule of an extension.
fn submodule(
    parent: &Bound<'_, PyModule>,
    name: &str,
    register: fn(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let py = parent.py();
    let module = PyModule::new(py, &format!("cv_native.{name}"))?;
    register(&module)?;
    parent.add(name, &module)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item(format!("cv_native._native.{name}"), module)
}
