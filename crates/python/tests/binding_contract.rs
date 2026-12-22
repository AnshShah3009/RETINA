//! Tests of the binding layer that Python cannot reach: a panic or an error inside
//! Rust must become an ordinary Python exception.
//!
//! Everything else is tested from Python, in `tests/test_*.py`.
//!
//! A test binary that calls PyO3 has to link libpython, which the shipped cdylib
//! must not do. `build.rs` adds the linker flags only when `CV_PYTHON_LINK_LIB` is
//! set, and the feature keeps the plain `cargo test` free of them:
//!
//! ```sh
//! CV_PYTHON_LINK_LIB=1 cargo test -p cv-python --features python-link-tests \
//!     --test binding_contract
//! ```
#![cfg(feature = "python-link-tests")]

use cv_native::errors::Error;
use cv_native::helpers::run;
use pyo3::exceptions::{
    PyException, PyMemoryError, PyNotImplementedError, PyOSError, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;

/// Run `f` as a binding would, and return the exception it raises.
fn raised(f: impl FnOnce() -> Result<(), Error> + Send) -> PyErr {
    Python::initialize();
    Python::attach(|py| run(py, "imgproc.blur", f)).expect_err("must raise")
}

#[test]
fn a_panic_becomes_a_runtime_error() {
    let index = std::hint::black_box(7);
    let formatted = raised(move || {
        let _ = [0u8; 3].iter().nth(index).expect("index 7 of 3");
        Ok(())
    });
    let literal = raised(|| panic!("boom"));
    Python::attach(|py| {
        for (error, message) in [(formatted, "index 7 of 3"), (literal, "boom")] {
            // PanicException derives from BaseException, so this would not hold for it.
            assert!(error.is_instance_of::<PyException>(py));
            assert!(error.is_instance_of::<PyRuntimeError>(py));
            assert_eq!(
                error.value(py).to_string(),
                format!("imgproc.blur: internal error: {message}")
            );
        }
    });
}

#[test]
fn each_error_kind_has_its_exception() {
    let value = raised(|| Err(cv_core::Error::DimensionMismatch("a".into()).into()));
    let io = raised(|| Err(std::io::Error::other("a").into()));
    let memory = raised(|| Err(Error::Memory("a".into())));
    let unsupported = raised(|| Err(Error::NotSupported("a".into())));
    let runtime = raised(|| Err(cv_core::Error::RuntimeError("a".into()).into()));
    Python::attach(|py| {
        assert!(value.is_instance_of::<PyValueError>(py), "{value}");
        assert!(io.is_instance_of::<PyOSError>(py), "{io}");
        assert!(memory.is_instance_of::<PyMemoryError>(py), "{memory}");
        assert!(
            unsupported.is_instance_of::<PyNotImplementedError>(py),
            "{unsupported}"
        );
        assert!(runtime.is_instance_of::<PyRuntimeError>(py), "{runtime}");
    });
}
