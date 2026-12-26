//! LAS and LAZ files with everything that a laser scanner notes for a point.

use std::path::PathBuf;

use cv_core::PointCloud;
use cv_io::LasData;
use nalgebra::Vector3;
use numpy::PyArray1;
use pyo3::prelude::*;

use super::{format_of, offset_to_py, read_offset, read_path, write_path};
use crate::functions;
use crate::geometry::{Points, PyPointCloud, colors_to_py, read_cloud, read_colors};
use crate::helpers::{array1, read, rows, same_length, value_error};

const LAS: &[(&str, ())] = &[("las", ()), ("laz", ())];

/// What a LAS or LAZ file says about its points. Get one from `read_las`; `len()` is the number
/// of points.
///
/// `colors` and `gps_times` are None if the file has none. Every file has the other attributes;
/// they are 0 where the program that wrote it did not know them, and None if there are no points.
#[pyclass(module = "cv_native.io", frozen)]
pub struct LasPoints {
    data: LasData,
    offset: Vector3<f64>,
}

#[pymethods]
impl LasPoints {
    /// The points relative to `offset`, (N, 3) float32. `points + offset` is what the file
    /// holds.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Points<'py>> {
        rows(py, self.data.points.iter().map(|&p| p.into()))
    }

    /// The first point of the file, rounded to whole units, (3,) float64.
    #[getter]
    fn offset<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        offset_to_py(py, self.offset)
    }

    /// The colors, (N, 3) float32 RGB in [0, 1].
    #[getter]
    fn colors<'py>(&self, py: Python<'py>) -> PyResult<Option<Points<'py>>> {
        colors_to_py(py, self.data.colors.as_deref())
    }

    /// The strength of the echo, (N,) float32 in [0, 1].
    #[getter]
    fn intensities<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.data.intensities.clone().map(|v| array1(py, v))
    }

    /// The ASPRS class of each point, (N,) uint8: 2 is ground, 5 high vegetation, 6 a building.
    #[getter]
    fn classifications<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<u8>>> {
        self.data.classifications.clone().map(|v| array1(py, v))
    }

    /// Which echo of its pulse a point is, (N,) uint8, from 1.
    #[getter]
    fn return_numbers<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<u8>>> {
        self.data.return_numbers.clone().map(|v| array1(py, v))
    }

    /// How many echoes the pulse of a point has, (N,) uint8.
    #[getter]
    fn number_of_returns<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<u8>>> {
        self.data.number_of_returns.clone().map(|v| array1(py, v))
    }

    /// When each point was measured, (N,) float64 seconds of GPS time.
    #[getter]
    fn gps_times<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.data.gps_times.clone().map(|v| array1(py, v))
    }

    /// Return the points, relative to `offset`, and their colors as a geometry.PointCloud.
    fn to_point_cloud(&self) -> PyPointCloud {
        let mut cloud = PointCloud::new(self.data.points.clone());
        cloud.colors = self.data.colors.clone();
        PyPointCloud(cloud)
    }

    fn __len__(&self) -> usize {
        self.data.points.len()
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.offset.into();
        let n = self.data.points.len();
        format!("LasPoints({n} points, offset ({x}, {y}, {z}))")
    }
}

/// Read a laser scan with the attributes of its points.
///
/// Args:
///     path: a file that ends in .las or .laz, of version 1.0 to 1.4.
///
/// Returns:
///     A LasPoints with points, offset, colors, intensities, classifications, return_numbers,
///     number_of_returns and gps_times. For the points alone, `read_point_cloud` is enough.
///
/// Example:
///     >>> import os, tempfile
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> points = np.array([[0, 0, 0], [1, 2, 0.5]], np.float32)
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "scan.laz")
///     ...     io.write_las(path, points, classifications=np.array([2, 5], np.uint8))
///     ...     scan = io.read_las(path)
///     >>> scan.points[scan.classifications == 5]
///     array([[1. , 2. , 0.5]], dtype=float32)
#[pyfunction]
fn read_las(py: Python<'_>, path: PathBuf) -> PyResult<LasPoints> {
    format_of(&path, LAS)?;
    read_path(py, "read_las", &path, |path| {
        let (data, offset) = cv_io::read_las_with_offset(path)?;
        Ok(LasPoints { data, offset })
    })
}

/// Write a laser scan with the attributes of its points.
///
/// Args:
///     path: a file that ends in .las, or in .laz to compress it. An existing file is replaced.
///     points: (N, 3) float32, or a geometry.PointCloud with colors.
///     colors: (N, 3) float32 in [0, 1], RGB. The file keeps 16 bits per channel.
///     intensities: (N,) float32 in [0, 1], kept in 16 bits.
///     classifications: (N,) uint8, up to 31 but not 12, which LAS 1.4 no longer uses.
///     return_numbers: (N,) uint8, up to 7.
///     number_of_returns: (N,) uint8, up to 7.
///     gps_times: (N,) float64, seconds.
///     offset: (x, y, z) to add to the points, as LasPoints has it.
///
/// A coordinate is rounded to a step of at most 1 mm, or a millionth of the size of the cloud if
/// that is less.
///
/// Example:
///     >>> import os, tempfile
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> points = np.array([[0, 0, 0], [1, 2, 0.5]], np.float32)
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "scan.las")
///     ...     io.write_las(path, points, offset=(500_000, 5_000_000, 420))
///     ...     io.read_las(path)
///     LasPoints(2 points, offset (500000, 5000000, 420))
#[pyfunction]
#[pyo3(signature = (path, points, *, colors=None, intensities=None, classifications=None,
                    return_numbers=None, number_of_returns=None, gps_times=None, offset=None))]
#[allow(clippy::too_many_arguments)]
fn write_las(
    py: Python<'_>,
    path: PathBuf,
    points: &Bound<'_, PyAny>,
    colors: Option<&Bound<'_, PyAny>>,
    intensities: Option<&Bound<'_, PyAny>>,
    classifications: Option<&Bound<'_, PyAny>>,
    return_numbers: Option<&Bound<'_, PyAny>>,
    number_of_returns: Option<&Bound<'_, PyAny>>,
    gps_times: Option<&Bound<'_, PyAny>>,
    offset: Option<[f64; 3]>,
) -> PyResult<()> {
    format_of(&path, LAS)?;
    let offset = read_offset(offset)?.unwrap_or_default();
    let mut data = cv_io::point_cloud_to_las(&read_cloud("points", points)?);
    let n = data.points.len();
    if colors.is_some() {
        data.colors = read_colors(colors, n)?;
    }
    data.intensities = attribute("intensities", intensities, n, |v: f32| {
        (0.0..=1.0).contains(&v)
    })?;
    data.classifications = attribute("classifications", classifications, n, |v: u8| {
        v < 32 && v != 12
    })?;
    data.return_numbers = attribute("return_numbers", return_numbers, n, |v: u8| v < 8)?;
    data.number_of_returns = attribute("number_of_returns", number_of_returns, n, |v: u8| v < 8)?;
    data.gps_times = attribute("gps_times", gps_times, n, f64::is_finite)?;
    write_path(py, "write_las", &path, |path| {
        Ok(cv_io::write_las_with_offset(path, &data, &offset)?)
    })
}

/// One value per point, each of which the format can hold.
fn attribute<T: numpy::Element + Copy + std::fmt::Display>(
    name: &str,
    values: Option<&Bound<'_, PyAny>>,
    count: usize,
    fits: impl Fn(T) -> bool,
) -> PyResult<Option<Vec<T>>> {
    let Some(values) = values else {
        return Ok(None);
    };
    let values = read::<T>(name, values, "(N,)")?.data;
    same_length(name, values.len(), count)?;
    match values.iter().find(|&&v| !fits(v)) {
        Some(bad) => Err(value_error(name, format!("a LAS file cannot hold {bad}"))),
        None => Ok(Some(values)),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<LasPoints>()?;
    functions!(m, read_las, write_las);
    Ok(())
}
