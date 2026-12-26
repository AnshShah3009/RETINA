//! The one mapping from RETINA's error types to Python exceptions.
//!
//! | RETINA                                             | Python                |
//! |----------------------------------------------------|-----------------------|
//! | invalid input, dimension mismatch, parse error      | `ValueError`          |
//! | I/O                                                | `OSError`             |
//! | memory                                             | `MemoryError`         |
//! | not supported                                      | `NotImplementedError` |
//! | device, GPU, algorithm and everything else          | `RuntimeError`        |
//!
//! A new crate error needs one `From<ThatError> for Error` here; bindings then
//! use `?` inside [`crate::helpers::run`].

use pyo3::PyErr;
use pyo3::exceptions::{
    PyMemoryError, PyNotImplementedError, PyOSError, PyRuntimeError, PyValueError,
};

/// A RETINA failure, sorted by the Python exception it becomes.
///
/// It holds no Python object, so it can be produced while the GIL is released.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Value(String),
    Io(String),
    Memory(String),
    NotSupported(String),
    Runtime(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// Put what the failure is about, such as the name of a file, in front of the message.
    #[must_use]
    pub fn about(self, what: impl std::fmt::Display) -> Self {
        let named = |m: String| format!("{what}: {m}");
        match self {
            Self::Value(m) => Self::Value(named(m)),
            Self::Io(m) => Self::Io(named(m)),
            Self::Memory(m) => Self::Memory(named(m)),
            Self::NotSupported(m) => Self::NotSupported(named(m)),
            Self::Runtime(m) => Self::Runtime(named(m)),
        }
    }
}

impl From<Error> for PyErr {
    fn from(e: Error) -> Self {
        match e {
            Error::Value(m) => PyValueError::new_err(m),
            Error::Io(m) => PyOSError::new_err(m),
            Error::Memory(m) => PyMemoryError::new_err(m),
            Error::NotSupported(m) => PyNotImplementedError::new_err(m),
            Error::Runtime(m) => PyRuntimeError::new_err(m),
        }
    }
}

impl From<cv_core::Error> for Error {
    fn from(e: cv_core::Error) -> Self {
        use cv_core::Error as E;
        let message = e.to_string();
        match e {
            E::InvalidInput(_) | E::DimensionMismatch(_) | E::ParseError(_) => Self::Value(message),
            E::MemoryError(_) => Self::Memory(message),
            E::IoError(_) => Self::Io(message),
            _ => Self::Runtime(message),
        }
    }
}

impl From<cv_hal::Error> for Error {
    fn from(e: cv_hal::Error) -> Self {
        use cv_hal::Error as E;
        let message = e.to_string();
        match e {
            E::CoreError(inner) => inner.into(),
            E::InvalidInput(_) => Self::Value(message),
            E::MemoryError(_) => Self::Memory(message),
            E::NotSupported(_) => Self::NotSupported(message),
            _ => Self::Runtime(message),
        }
    }
}

impl From<cv_runtime::Error> for Error {
    fn from(e: cv_runtime::Error) -> Self {
        use cv_runtime::Error as E;
        let message = e.to_string();
        match e {
            E::CoreError(inner) => inner.into(),
            E::HalError(inner) => inner.into(),
            E::MemoryError(_) => Self::Memory(message),
            E::NotSupported(_) => Self::NotSupported(message),
            _ => Self::Runtime(message),
        }
    }
}

impl From<cv_videoio::VideoError> for Error {
    fn from(e: cv_videoio::VideoError) -> Self {
        use cv_videoio::VideoError as E;
        let message = e.to_string();
        match e {
            E::CoreError(inner) => inner.into(),
            E::Io(_) => Self::Io(message),
            E::InvalidParameters(_) => Self::Value(message),
            _ => Self::Runtime(message),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::Error;

    #[test]
    fn errors_keep_their_kind_through_nested_crates() {
        let core = cv_core::Error::InvalidInput("ksize".into());
        let nested = cv_runtime::Error::HalError(cv_hal::Error::CoreError(core));
        assert_eq!(
            Error::from(nested),
            Error::Value("Invalid input: ksize".into())
        );
        assert!(matches!(
            Error::from(cv_core::Error::IoError("x".into())),
            Error::Io(_)
        ));
        assert!(matches!(
            Error::from(cv_hal::Error::NotSupported("x".into())),
            Error::NotSupported(_)
        ));
        assert!(matches!(
            Error::from(cv_core::Error::AlgorithmError("x".into())),
            Error::Runtime(_)
        ));
    }
}
