//! Scenes of 3D Gaussians, in PLY and `.splat` files.

use std::io::{Read, Write};
use std::path::PathBuf;

use cv_io::Splat;
use cv_rendering::gaussian_splatting::io::{gaussian_cloud_to_ply_bytes, parse_ply_gaussian_cloud};
use cv_rendering::{Gaussian, GaussianCloud, SphericalHarmonics};
use nalgebra::{Point3, Quaternion, Vector3, Vector4};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::prelude::*;

use super::{format_of, read_file, write_file};
use crate::errors::Error;
use crate::functions;
use crate::geometry::Points;
use crate::helpers::{array1, finite, points, read, rows, run, same_length, value_error};

#[derive(Clone, Copy)]
enum Format {
    Ply,
    Splat,
}

const FORMATS: &[(&str, Format)] = &[("ply", Format::Ply), ("splat", Format::Splat)];

/// A scene of 3D Gaussians, ready to draw: scales and opacities are the values themselves, not
/// the logarithms and logits that a PLY file holds.
///
/// Args:
///     positions: (N, 3) float32, the centers.
///     scales: (N, 3) float32, the standard deviation along the axes of each Gaussian.
///     rotations: (N, 4) float32 quaternions (w, x, y, z) that turn those axes into the axes of
///         the scene. They are normalized.
///     opacities: (N,) float32 in [0, 1].
///     colors: (N, 3) float32 RGB, the part of the color that is the same from all sides. 0 to 1
///         is what a screen can show.
///     sh: (N, K, 3) float32 with K 3, 8 or 15: the spherical harmonics of degree 1 to 3, by
///         which the color depends on the direction. None if it does not.
///
/// The array attributes are copies. `len()` is the number of Gaussians.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> ball = np.zeros((1, 3), np.float32)
///     >>> io.Splats(
///     ...     positions=ball,
///     ...     scales=ball + 0.1,
///     ...     rotations=np.array([[1, 0, 0, 0]], np.float32),
///     ...     opacities=np.ones(1, np.float32),
///     ...     colors=ball,
///     ... )
///     Splats(1 Gaussians, degree 0)
#[pyclass(module = "cv_native.io", frozen)]
pub struct Splats {
    cloud: GaussianCloud,
    /// Coefficients per channel beyond the first, the same for all Gaussians.
    rest: usize,
}

#[pymethods]
impl Splats {
    #[new]
    #[pyo3(signature = (positions, scales, rotations, opacities, colors, sh=None))]
    fn new(
        positions: &Bound<'_, PyAny>,
        scales: &Bound<'_, PyAny>,
        rotations: &Bound<'_, PyAny>,
        opacities: &Bound<'_, PyAny>,
        colors: &Bound<'_, PyAny>,
        sh: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let positions = points("positions", positions)?;
        finite("positions", &positions)?;
        let n = positions.len();
        let column = |name: &str, array: &Bound<'_, PyAny>, shape: &str| {
            let input = read::<f32>(name, array, shape)?;
            same_length(name, input.shape[0], n)?;
            check(
                name,
                &input.data,
                input.data.len() / n.max(1),
                f32::is_finite,
                "finite values",
            )?;
            Ok::<_, PyErr>(input)
        };
        let scales = column("scales", scales, "(N, 3)")?.data;
        check("scales", &scales, 3, |v| v >= 0.0, "no negative scale")?;
        let rotations = column("rotations", rotations, "(N, 4)")?.data;
        let opacities = column("opacities", opacities, "(N,)")?.data;
        check(
            "opacities",
            &opacities,
            1,
            |v| (0.0..=1.0).contains(&v),
            "0 to 1",
        )?;
        let colors = column("colors", colors, "(N, 3)")?.data;
        let sh = sh.map(|sh| column("sh", sh, "(N, K, 3)")).transpose()?;
        let rest = sh.as_ref().map_or(0, |sh| sh.shape[1]);
        let degree = match rest {
            0 => 0,
            3 => 1,
            8 => 2,
            15 => 3,
            _ => {
                return Err(value_error(
                    "sh",
                    format!("K must be 3, 8 or 15, got {rest}"),
                ));
            }
        };
        let sh = sh.map(|sh| sh.data).unwrap_or_default();

        let gaussians = (0..n).map(|i| {
            let mut coeffs = Vec::with_capacity(3 * (1 + rest));
            coeffs.extend_from_slice(&colors[3 * i..][..3]);
            coeffs.extend_from_slice(&sh[3 * rest * i..][..3 * rest]);
            let q = &rotations[4 * i..][..4];
            Gaussian {
                position: positions[i],
                scale: Vector3::from_column_slice(&scales[3 * i..][..3]),
                rotation: unit([q[0], q[1], q[2], q[3]]),
                opacity: opacities[i],
                spherical_harmonics: SphericalHarmonics { coeffs, degree },
                features: Vector3::zeros(),
            }
        });
        Ok(Self {
            cloud: GaussianCloud::from_gaussians(gaussians.collect()),
            rest,
        })
    }

    /// The centers, (N, 3) float32.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> PyResult<Points<'py>> {
        rows(py, self.cloud.gaussians.iter().map(|g| g.position.into()))
    }

    /// The standard deviations along the axes of each Gaussian, (N, 3) float32.
    #[getter]
    fn scales<'py>(&self, py: Python<'py>) -> PyResult<Points<'py>> {
        rows(py, self.cloud.gaussians.iter().map(|g| g.scale.into()))
    }

    /// The rotations as unit quaternions (w, x, y, z), (N, 4) float32.
    #[getter]
    fn rotations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let q = self.cloud.gaussians.iter().map(|g| g.rotation);
        rows(py, q.map(|q| [q.w, q.x, q.y, q.z]))
    }

    /// The opacities, (N,) float32 in [0, 1].
    #[getter]
    fn opacities<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let gaussians = self.cloud.gaussians.iter();
        array1(py, gaussians.map(|g| g.opacity).collect())
    }

    /// The colors without the part that depends on the direction, (N, 3) float32 RGB.
    #[getter]
    fn colors<'py>(&self, py: Python<'py>) -> PyResult<Points<'py>> {
        let harmonics = self.cloud.gaussians.iter().map(|g| &g.spherical_harmonics);
        rows(py, harmonics.map(|sh| sh.dc().into()))
    }

    /// The spherical harmonics of degree 1 and more, (N, K, 3) float32, or None.
    #[getter]
    fn sh<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray3<f32>>>> {
        if self.rest == 0 {
            return Ok(None);
        }
        let gaussians = self.cloud.gaussians.iter();
        let all = gaussians.flat_map(|g| &g.spherical_harmonics.coeffs[3..]);
        array1(py, all.copied().collect())
            .reshape([self.cloud.num_gaussians(), self.rest, 3])
            .map(Some)
    }

    fn __len__(&self) -> usize {
        self.cloud.num_gaussians()
    }

    fn __repr__(&self) -> String {
        let degree = (self.rest + 1).isqrt() - 1;
        let n = self.cloud.num_gaussians();
        format!("Splats({n} Gaussians, degree {degree})")
    }
}

/// Refuse the first row with a value that does not pass.
fn check(
    name: &str,
    values: &[f32],
    columns: usize,
    passes: impl Fn(f32) -> bool,
    expected: &str,
) -> PyResult<()> {
    match values.iter().position(|&v| !passes(v)) {
        Some(i) => Err(value_error(
            name,
            format!(
                "expected {expected}, got {} in row {}",
                values[i],
                i / columns
            ),
        )),
        None => Ok(()),
    }
}

/// A quaternion (w, x, y, z) in the order of cv-rendering, with length 1. Zero stands for no
/// rotation.
fn unit([w, x, y, z]: [f32; 4]) -> Vector4<f32> {
    // In float64, where the squares neither overflow nor vanish.
    let q = Vector4::new(x, y, z, w).cast::<f64>();
    q.try_normalize(0.0)
        .map_or_else(Vector4::w, |q| q.cast::<f32>())
}

fn from_splat(splat: &Splat) -> Gaussian {
    let q = splat.rotation;
    Gaussian {
        position: splat.position,
        scale: splat.scale,
        rotation: unit([q.w, q.i, q.j, q.k]),
        opacity: splat.opacity,
        spherical_harmonics: SphericalHarmonics::from_dc(splat.color.into()),
        features: Vector3::zeros(),
    }
}

fn to_splat(gaussian: &Gaussian) -> Splat {
    let q = gaussian.rotation;
    Splat {
        position: Point3::from(gaussian.position.coords),
        scale: gaussian.scale,
        color: gaussian.spherical_harmonics.dc().into(),
        opacity: gaussian.opacity,
        rotation: Quaternion::new(q.w, q.x, q.y, q.z),
    }
}

/// Read a scene of 3D Gaussians.
///
/// Args:
///     path: a file that ends in .ply, as the trainers of Gaussian splatting write it, or in
///         .splat, as web viewers load it. The latter has no `sh`.
///
/// Returns:
///     A Splats.
///
/// Raises:
///     OSError: the file cannot be read; FileNotFoundError if there is none.
///     ValueError: the file is damaged, or is a .ply file without Gaussians.
///
/// Example:
///     >>> import os, tempfile
///     >>> from cv_native import io
///     >>> record = bytes(12) + bytes([0, 0, 128, 63] * 3) + bytes([255, 0, 0, 255, 255, 128, 128, 128])
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "scene.splat")
///     ...     with open(path, "wb") as file:
///     ...         _ = file.write(record)
///     ...     scene = io.read_splats(path)
///     >>> scene.colors
///     array([[1., 0., 0.]], dtype=float32)
#[pyfunction]
fn read_splats(py: Python<'_>, path: PathBuf) -> PyResult<Splats> {
    let format = format_of(&path, FORMATS)?;
    read_file(py, "read_splats", &path, |mut file| {
        let cloud = match format {
            Format::Splat => {
                let splats = cv_io::read_splat(file)?;
                GaussianCloud::from_gaussians(splats.iter().map(from_splat).collect())
            }
            Format::Ply => {
                let mut bytes = Vec::new();
                file.read_to_end(&mut bytes)?;
                parse_ply_gaussian_cloud(&bytes).map_err(Error::Value)?
            }
        };
        let first = cloud.gaussians.first();
        let rest = first.map_or(0, |g| g.spherical_harmonics.coeffs.len() / 3 - 1);
        Ok(Splats { cloud, rest })
    })
}

/// Write a scene of 3D Gaussians.
///
/// Args:
///     path: a file that ends in .ply for everything in float32, or in .splat for a small file
///         without `sh`, in which colors, opacities and rotations have 8 bits. An existing file
///         is replaced.
///     splats: Splats.
///
/// A .ply file holds logits of the opacities, which are limited to 0.0001 to 0.9999 for that.
///
/// Example:
///     >>> import os, tempfile
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> at = np.zeros((2, 3), np.float32)
///     >>> turn = np.array([[1, 0, 0, 0]] * 2, np.float32)
///     >>> scene = io.Splats(at, at + 0.1, turn, np.ones(2, np.float32), at + 0.5)
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     path = os.path.join(folder, "scene.splat")
///     ...     io.write_splats(path, scene)
///     ...     os.path.getsize(path)
///     64
#[pyfunction]
fn write_splats(py: Python<'_>, path: PathBuf, splats: PyRef<'_, Splats>) -> PyResult<()> {
    let format = format_of(&path, FORMATS)?;
    let cloud = &splats.cloud;
    // Encoded first: a scene that the format refuses must not cost the old file.
    let bytes = run(py, "write_splats", || {
        Ok(match format {
            Format::Ply => gaussian_cloud_to_ply_bytes(cloud),
            Format::Splat => {
                let splats: Vec<Splat> = cloud.gaussians.iter().map(to_splat).collect();
                let mut bytes = Vec::new();
                cv_io::write_splat(&mut bytes, &splats)?;
                bytes
            }
        })
    })?;
    write_file(
        py,
        "write_splats",
        &path,
        |file| Ok(file.write_all(&bytes)?),
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Splats>()?;
    functions!(m, read_splats, write_splats);
    Ok(())
}
