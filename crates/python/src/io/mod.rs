//! `cv_native.io`: point clouds, meshes, Gaussian splats and datasets on disk
//! (cv-io, cv-rendering).

mod colmap;
mod datasets;
mod las;
mod shapes;
mod splats;

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

use nalgebra::Vector3;
use numpy::PyArray1;
use pyo3::exceptions::{PyIsADirectoryError, PyOSError};
use pyo3::prelude::*;

use crate::errors::{Error, Result};
use crate::helpers::{array1, run, value_error};

/// The buffer of a file: large, because a cloud is read from start to end.
const BUFFER: usize = 1 << 20;

/// The exception that Python's `open` raises for the same failure, such as
/// `FileNotFoundError`, with the path in it.
fn os_error(e: &std::io::Error, path: &Path) -> PyErr {
    let path = path.as_os_str().to_owned();
    let Some(code) = e.raw_os_error() else {
        return PyOSError::new_err(format!("{e}: '{}'", path.to_string_lossy()));
    };
    let text = e.to_string();
    let text = text.split(" (os error").next().unwrap_or_default();
    // `OSError` picks its subclass by the error number. The fourth argument is that number on
    // Windows, and is ignored elsewhere.
    PyOSError::new_err((code, text.to_owned(), path, code))
}

/// Run a reader on an open file. A message about its content names the file.
fn read_file<T: Send>(
    py: Python<'_>,
    what: &str,
    path: &Path,
    read: impl FnOnce(BufReader<File>) -> Result<T> + Send,
) -> PyResult<T> {
    let file = open(path)?;
    run(py, what, || {
        read(BufReader::with_capacity(BUFFER, file)).map_err(|e| unreadable(e, path))
    })
}

fn open(path: &Path) -> PyResult<File> {
    let file = File::open(path).map_err(|e| os_error(&e, path))?;
    // Unix opens a folder and fails later, when nobody knows the error number any more.
    if file.metadata().is_ok_and(|m| m.is_dir()) {
        let path = path.as_os_str().to_owned();
        return Err(PyIsADirectoryError::new_err((21, "Is a directory", path)));
    }
    Ok(file)
}

/// The error of a reader. The file is open by then, so what did not come from the operating
/// system is about its content: it ends too early, say, or is not UTF-8.
fn unreadable(e: Error, path: &Path) -> Error {
    let e = match e {
        Error::Io(message) if !message.contains("(os error ") => Error::Value(message),
        e => e,
    };
    about(e, path)
}

/// Like [`read_file`], for readers that open the file themselves.
pub(crate) fn read_path<T: Send>(
    py: Python<'_>,
    what: &str,
    path: &Path,
    read: impl FnOnce(&Path) -> Result<T> + Send,
) -> PyResult<T> {
    read_file(py, what, path, |file| {
        drop(file);
        read(path)
    })
}

/// Run a writer on a new file. Whatever can be wrong with the data has to be checked before,
/// since the file is empty from here on.
fn write_file(
    py: Python<'_>,
    what: &str,
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<()> + Send,
) -> PyResult<()> {
    let file = File::create(path).map_err(|e| os_error(&e, path))?;
    run(py, what, || {
        let mut file = BufWriter::with_capacity(BUFFER, file);
        write(&mut file)
            .and_then(|()| Ok(file.flush()?))
            .map_err(|e| about(e, path))
    })
}

/// Like [`write_file`], for writers that open the file themselves.
fn write_path(
    py: Python<'_>,
    what: &str,
    path: &Path,
    write: impl FnOnce(&Path) -> Result<()> + Send,
) -> PyResult<()> {
    // Not truncated: the writer may still refuse the data, and then nothing should change.
    let is_new = !path.exists();
    let mut open = OpenOptions::new();
    open.write(true).create(true).truncate(false);
    open.open(path).map_err(|e| os_error(&e, path))?;
    run(py, what, || write(path).map_err(|e| about(e, path))).inspect_err(|_| {
        if is_new {
            let _ = std::fs::remove_file(path);
        }
    })
}

/// Name the file in a message, unless the reader has done so.
fn about(e: Error, path: &Path) -> Error {
    let name = path.display().to_string();
    let (Error::Value(message)
    | Error::Io(message)
    | Error::Memory(message)
    | Error::NotSupported(message)
    | Error::Runtime(message)) = &e;
    if message.contains(&name) {
        e
    } else {
        e.about(name)
    }
}

/// The format that the ending of a file name stands for.
fn format_of<T: Copy>(path: &Path, formats: &[(&str, T)]) -> PyResult<T> {
    let ending = path.extension().unwrap_or_default().to_string_lossy();
    formats
        .iter()
        .find(|(known, _)| ending.eq_ignore_ascii_case(known))
        .map(|&(_, format)| format)
        .ok_or_else(|| {
            let known: Vec<String> = formats.iter().map(|(e, _)| format!(".{e}")).collect();
            value_error(
                "path",
                format!(
                    "expected a file name that ends in {}, got '{}'",
                    known.join(", "),
                    path.display()
                ),
            )
        })
}

/// An offset as float64, because it holds what float32 cannot.
fn offset_to_py(py: Python<'_>, offset: Vector3<f64>) -> Bound<'_, PyArray1<f64>> {
    array1(py, offset.as_slice().to_vec())
}

fn read_offset(offset: Option<[f64; 3]>) -> PyResult<Option<Vector3<f64>>> {
    match offset {
        Some(o) if !o.iter().all(|v| v.is_finite()) => Err(value_error(
            "offset",
            format!("expected finite values, got {o:?}"),
        )),
        _ => Ok(offset.map(Vector3::from)),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    shapes::register(m)?;
    las::register(m)?;
    splats::register(m)?;
    datasets::register(m)?;
    colmap::register(m)
}
