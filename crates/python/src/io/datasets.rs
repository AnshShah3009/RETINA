//! Trajectories and image lists of the TUM, KITTI and EuRoC datasets.

use std::io::Write;
use std::path::{Path, PathBuf};

use cv_core::Pose;
use cv_io::datasets::{euroc, kitti, tum};
use nalgebra::Vector3;
use numpy::{PyArray1, PyArray2, PyArray3};
use pyo3::prelude::*;

use super::{read_path, write_file};
use crate::errors::Error;
use crate::functions;
use crate::helpers::{
    array1, array2, matrix_to_py, poses as poses_from_py, poses_to_py, read, rows, same_length,
    value_error,
};

type Times<'py> = Bound<'py, PyArray1<f64>>;
type Nanoseconds<'py> = Bound<'py, PyArray1<i64>>;
type Poses<'py> = Bound<'py, PyArray3<f64>>;

// ── TUM RGB-D ────────────────────────────────────────────────────────────────

/// Read a list of images of a TUM RGB-D sequence, such as rgb.txt or depth.txt.
///
/// Args:
///     path: the file. Every line is a time and a file name; lines that begin with # are
///         comments.
///
/// Returns:
///     (timestamps, names): (N,) float64 seconds, and the file names, relative to the folder of
///     the sequence.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "rgb.txt")
///     ...     with open(path, "w") as file:
///     ...         _ = file.write("# color images\n0.5 rgb/a.png\n1.5 rgb/b.png\n")
///     ...     io.read_tum_images(path)
///     (array([0.5, 1.5]), ['rgb/a.png', 'rgb/b.png'])
#[pyfunction]
fn read_tum_images(py: Python<'_>, path: PathBuf) -> PyResult<(Times<'_>, Vec<String>)> {
    let entries = read_path(py, "read_tum_images", &path, |p| Ok(tum::read_index(p)?))?;
    let times = entries.iter().map(|e| e.timestamp).collect();
    let names = entries.into_iter().map(|e| e.filename).collect();
    Ok((array1(py, times), names))
}

/// Read the camera path of a TUM RGB-D sequence, groundtruth.txt. Many SLAM programs write
/// their result in the same form.
///
/// Args:
///     path: the file. Every line is `time tx ty tz qx qy qz qw`.
///
/// Returns:
///     (timestamps, poses): (N,) float64 seconds, and the (N, 4, 4) float64 camera-to-world
///     transforms: the last column is where the camera is.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "groundtruth.txt")
///     ...     with open(path, "w") as file:
///     ...         _ = file.write("0.5  1 2 3  0 0 0 1\n")
///     ...     times, poses = io.read_tum_trajectory(path)
///     >>> poses[0]
///     array([[1., 0., 0., 1.],
///            [0., 1., 0., 2.],
///            [0., 0., 1., 3.],
///            [0., 0., 0., 1.]])
#[pyfunction]
fn read_tum_trajectory(py: Python<'_>, path: PathBuf) -> PyResult<(Times<'_>, Poses<'_>)> {
    let rows = read_path(py, "read_tum_trajectory", &path, |p| {
        Ok(tum::read_groundtruth(p)?)
    })?;
    let times = rows.iter().map(|r| r.timestamp).collect();
    let poses = poses_to_py(py, rows.iter().map(|r| r.pose.matrix()))?;
    Ok((array1(py, times), poses))
}

/// Write a camera path as a TUM trajectory, which tools that compare paths, such as evo and the
/// scripts of the TUM benchmark, read.
///
/// Args:
///     path: the file. An existing one is replaced.
///     timestamps: (N,) float64 seconds.
///     poses: (N, 4, 4) float64 camera-to-world transforms. Invert world-to-camera ones first.
///
/// Example:
///     >>> import os, tempfile
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "result.txt")
///     ...     io.write_tum_trajectory(path, np.array([0.5]), np.eye(4)[None])
///     ...     print(open(path).read())
///     0.5 0 0 0 0 0 0 1
#[pyfunction]
fn write_tum_trajectory(
    py: Python<'_>,
    path: PathBuf,
    timestamps: &Bound<'_, PyAny>,
    poses: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let times = read::<f64>("timestamps", timestamps, "(N,)")?.data;
    if let Some(bad) = times.iter().find(|t| !t.is_finite()) {
        return Err(value_error(
            "timestamps",
            format!("expected finite values, got {bad}"),
        ));
    }
    let poses = poses_from_py("poses", poses)?;
    same_length("poses", poses.len(), times.len())?;
    write_file(py, "write_tum_trajectory", &path, |file| {
        for (time, pose) in times.iter().zip(&poses) {
            let (t, q) = (pose.translation, pose.rotation);
            writeln!(
                file,
                "{time} {} {} {} {} {} {} {}",
                t.x, t.y, t.z, q.i, q.j, q.k, q.w
            )?;
        }
        Ok(())
    })
}

/// Pair up two lists of times, such as those of color and depth images, as the associate.py of
/// the TUM benchmark does: the closest pairs first, and no entry twice.
///
/// Args:
///     first: (N,) float64 seconds, in any order.
///     second: (M,) float64 seconds, in any order.
///     max_difference: pairs that are further apart than this are left out.
///
/// Returns:
///     The pairs as indices into `first` and `second`, (P, 2) int64, ordered by time.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> color = np.array([0.0, 0.033, 0.066])
///     >>> depth = np.array([0.031, 0.064, 0.2])
///     >>> io.associate(color, depth)
///     array([[1, 0],
///            [2, 1]])
#[pyfunction]
#[pyo3(signature = (first, second, max_difference=0.02))]
fn associate<'py>(
    py: Python<'py>,
    first: &Bound<'py, PyAny>,
    second: &Bound<'py, PyAny>,
    max_difference: f64,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let entries = |name: &str, times: &Bound<'py, PyAny>| -> PyResult<Vec<tum::IndexEntry>> {
        let times = read::<f64>(name, times, "(N,)")?.data;
        let entry = |timestamp| tum::IndexEntry {
            timestamp,
            filename: String::new(),
        };
        Ok(times.into_iter().map(entry).collect())
    };
    let (first, second) = (entries("first", first)?, entries("second", second)?);
    if max_difference.is_nan() || max_difference < 0.0 {
        return Err(value_error(
            "max_difference",
            format!("expected 0 or more, got {max_difference}"),
        ));
    }
    let pairs = crate::helpers::run(py, "associate", || {
        Ok(tum::associate(&first, &second, max_difference))
    })?;
    rows(py, pairs.into_iter().map(|(a, b)| [a as i64, b as i64]))
}

/// Return the color camera of a TUM RGB-D sequence, from the calibration on the page of the
/// benchmark. Its images have 640 x 480 pixels.
///
/// Args:
///     sequence: the name of the sequence or of its folder, which contains freiburg1, freiburg2
///         or freiburg3.
///
/// Returns:
///     (camera_matrix, dist_coeffs): (3, 3) float64, and the (5,) float64 coefficients
///     (k1, k2, p1, p2, k3) of the lens, or None for freiburg3, whose images are undistorted.
///
/// Example:
///     >>> from cv_native import io
///     >>> camera_matrix, dist_coeffs = io.tum_camera("rgbd_dataset_freiburg1_desk")
///     >>> camera_matrix[0].tolist(), dist_coeffs.tolist()
///     ([517.3, 0.0, 318.6], [0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
#[pyfunction]
fn tum_camera<'py>(
    py: Python<'py>,
    sequence: &str,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Option<Times<'py>>)> {
    if !["freiburg1", "freiburg2", "freiburg3"]
        .iter()
        .any(|series| sequence.contains(series))
    {
        return Err(value_error(
            "sequence",
            format!("expected a name with freiburg1, freiburg2 or freiburg3, got '{sequence}'"),
        ));
    }
    let (camera, lens) = tum::colour_camera(sequence);
    let lens = lens.map(|d| array1(py, vec![d.k1, d.k2, d.p1, d.p2, d.k3]));
    Ok((matrix_to_py(py, &camera.matrix())?, lens))
}

// ── KITTI odometry ───────────────────────────────────────────────────────────

/// Read the camera path of a KITTI odometry sequence, such as poses/00.txt.
///
/// Args:
///     path: the file. Every line is a 3 x 4 matrix, row by row.
///
/// Returns:
///     The (N, 4, 4) float64 camera-to-world transforms of the left camera.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "00.txt")
///     ...     with open(path, "w") as file:
///     ...         _ = file.write("1 0 0 0  0 1 0 0  0 0 1 0\n1 0 0 0  0 1 0 0  0 0 1 0.8\n")
///     ...     io.read_kitti_poses(path)[:, :3, 3]
///     array([[0. , 0. , 0. ],
///            [0. , 0. , 0.8]])
#[pyfunction]
fn read_kitti_poses(py: Python<'_>, path: PathBuf) -> PyResult<Poses<'_>> {
    let poses = read_path(py, "read_kitti_poses", &path, |p| Ok(kitti::read_poses(p)?))?;
    poses_to_py(py, poses.iter().map(Pose::matrix))
}

/// Read the times of a KITTI odometry sequence, times.txt.
///
/// Args:
///     path: the file, with one time in seconds per line.
///
/// Returns:
///     (N,) float64.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "times.txt")
///     ...     with open(path, "w") as file:
///     ...         _ = file.write("0.000000e+00\n1.037900e-01\n")
///     ...     io.read_kitti_times(path)
///     array([0.     , 0.10379])
#[pyfunction]
fn read_kitti_times(py: Python<'_>, path: PathBuf) -> PyResult<Times<'_>> {
    let times = read_path(py, "read_kitti_times", &path, |p| Ok(kitti::read_times(p)?))?;
    Ok(array1(py, times))
}

// ── EuRoC MAV ────────────────────────────────────────────────────────────────

/// Read the list of images of a EuRoC camera, such as mav0/cam0/data.csv.
///
/// Args:
///     path: the file.
///
/// Returns:
///     (timestamps, names): (N,) int64 nanoseconds, and the names of the files in the folder
///     data next to it.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "data.csv")
///     ...     with open(path, "w") as file:
///     ...         _ = file.write("#timestamp [ns],filename\n1403636579763555584,1.png\n")
///     ...     io.read_euroc_images(path)
///     (array([1403636579763555584]), ['1.png'])
#[pyfunction]
fn read_euroc_images(py: Python<'_>, path: PathBuf) -> PyResult<(Nanoseconds<'_>, Vec<String>)> {
    let entries = read_path(py, "read_euroc_images", &path, |p| {
        Ok(euroc::read_image_index(p)?)
    })?;
    let times = entries.iter().map(|e| e.timestamp_ns).collect();
    let names = entries.into_iter().map(|e| e.filename).collect();
    Ok((array1(py, times), names))
}

/// Read the measurements of a EuRoC sensor, such as mav0/imu0/data.csv.
///
/// Args:
///     path: the file. The first column is the time.
///
/// Returns:
///     (timestamps, values): (N,) int64 nanoseconds, and the other columns, (N, C) float64. For
///     an IMU those are the angular velocity in rad/s and the acceleration in m/s², three each.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "data.csv")
///     ...     with open(path, "w") as file:
///     ...         _ = file.write("#t [ns],wx,wy,wz,ax,ay,az\n1403636579758555392,0,0,0.5,9.8,0,0\n")
///     ...     times, values = io.read_euroc_sensor(path)
///     >>> times, values[:, 3:]
///     (array([1403636579758555392]), array([[9.8, 0. , 0. ]]))
#[pyfunction]
fn read_euroc_sensor(
    py: Python<'_>,
    path: PathBuf,
) -> PyResult<(Nanoseconds<'_>, Bound<'_, PyArray2<f64>>)> {
    let (times, values, columns) = read_path(py, "read_euroc_sensor", &path, |path| {
        let table = euroc::read_csv(path)?;
        let times = first_column(path)?;
        let columns = table.first().map_or(0, |row| row.len() - 1);
        let values: Vec<f64> = table.iter().flat_map(|row| &row[1..]).copied().collect();
        Ok((times, values, columns))
    })?;
    if columns == 0 {
        // `array2` cannot tell the number of rows from no values.
        let empty = array1(py, values);
        let shape = [times.len(), 0];
        return Ok((
            array1(py, times),
            numpy::PyArrayMethods::reshape(&empty, shape)?,
        ));
    }
    Ok((array1(py, times), array2(py, values, columns)?))
}

/// The first column of a table as integers. `read_csv` gives it as `f64`, which rounds times in
/// nanoseconds to 256, so that they no longer equal those of the images.
fn first_column(path: &Path) -> crate::errors::Result<Vec<i64>> {
    let text = std::fs::read_to_string(path)?;
    let lines = text.lines().map(str::trim).enumerate();
    lines
        .filter(|(_, line)| !line.is_empty() && !line.starts_with('#'))
        .map(|(i, line)| {
            let field = line.split(',').next().unwrap_or_default().trim();
            field.parse().map_err(|_| {
                let line = i + 1;
                Error::Value(format!(
                    "line {line}: '{field}' is not a time in nanoseconds"
                ))
            })
        })
        .collect()
}

/// The motion of a EuRoC sequence as `read_euroc_groundtruth` returns it. `len()` is the number
/// of samples.
#[pyclass(module = "cv_native.io", frozen)]
pub struct EurocGroundTruth {
    states: Vec<euroc::GroundTruthState>,
}

impl EurocGroundTruth {
    fn vectors<'py>(
        &self,
        py: Python<'py>,
        field: impl Fn(&euroc::GroundTruthState) -> Vector3<f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows(py, self.states.iter().map(|s| field(s).into()))
    }
}

#[pymethods]
impl EurocGroundTruth {
    /// The times, (N,) int64 nanoseconds.
    #[getter]
    fn timestamps<'py>(&self, py: Python<'py>) -> Nanoseconds<'py> {
        array1(py, self.states.iter().map(|s| s.timestamp_ns).collect())
    }

    /// The body-to-world transforms, (N, 4, 4) float64. The body is the IMU.
    #[getter]
    fn poses<'py>(&self, py: Python<'py>) -> PyResult<Poses<'py>> {
        poses_to_py(py, self.states.iter().map(|s| s.pose.matrix()))
    }

    /// The velocities in the world, (N, 3) float64 m/s.
    #[getter]
    fn velocities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.vectors(py, |s| s.velocity)
    }

    /// The bias of the gyroscope, (N, 3) float64 rad/s.
    #[getter]
    fn gyro_biases<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.vectors(py, |s| s.gyro_bias)
    }

    /// The bias of the accelerometer, (N, 3) float64 m/s².
    #[getter]
    fn accel_biases<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        self.vectors(py, |s| s.accel_bias)
    }

    fn __len__(&self) -> usize {
        self.states.len()
    }

    fn __repr__(&self) -> String {
        format!("EurocGroundTruth({} samples)", self.states.len())
    }
}

/// Read the true motion of a EuRoC sequence, mav0/state_groundtruth_estimate0/data.csv.
///
/// Args:
///     path: the file.
///
/// Returns:
///     A EurocGroundTruth with timestamps, poses, velocities, gyro_biases and accel_biases.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "data.csv")
///     ...     with open(path, "w") as file:
///     ...         _ = file.write("1403636580838555648,4,-1,0.5,1,0,0,0,0,0,2,0,0,0,0,0,0\n")
///     ...     truth = io.read_euroc_groundtruth(path)
///     >>> truth.poses[0, :3, 3], truth.velocities[0]
///     (array([ 4. , -1. ,  0.5]), array([0., 0., 2.]))
#[pyfunction]
fn read_euroc_groundtruth(py: Python<'_>, path: PathBuf) -> PyResult<EurocGroundTruth> {
    read_path(py, "read_euroc_groundtruth", &path, |p| {
        let states = euroc::read_groundtruth(p)?;
        Ok(EurocGroundTruth { states })
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<EurocGroundTruth>()?;
    functions!(
        m,
        read_tum_images,
        read_tum_trajectory,
        write_tum_trajectory,
        associate,
        tum_camera,
        read_kitti_poses,
        read_kitti_times,
        read_euroc_images,
        read_euroc_sensor,
        read_euroc_groundtruth,
    );
    Ok(())
}
