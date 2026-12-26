//! COLMAP models: cameras, images and points.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use cv_io::datasets::colmap::{self, Camera, Image, Point2D, Point3D};
use nalgebra::Matrix3;
use numpy::{PyArray1, PyArray2};
use pyo3::exceptions::PyFileNotFoundError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::write_path;
use crate::functions;
use crate::helpers::{
    array1, matrix_to_py, points_f64, pose, read, rows, run, same_length, value_error,
};

/// A camera of a COLMAP model.
///
/// Args:
///     id: the number by which images refer to it.
///     model: COLMAP's name of the camera model, such as "PINHOLE" or "OPENCV".
///     size: (width, height) of the images.
///     params: (N,) float64, the parameters in COLMAP's order for the model.
///
/// COLMAP counts pixels from the corner of the image: the center of the first pixel is at
/// (0.5, 0.5), not at (0, 0) as in OpenCV and the rest of this package. Subtract 0.5 from the
/// principal point and from keypoints to go from COLMAP to there.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> camera = io.ColmapCamera(1, "SIMPLE_RADIAL", (640, 480), np.array([500, 320, 240, 0.1]))
///     >>> camera.camera_matrix
///     array([[500.,   0., 320.],
///            [  0., 500., 240.],
///            [  0.,   0.,   1.]])
#[pyclass(module = "cv_native.io", frozen)]
#[derive(Clone)]
pub struct ColmapCamera {
    inner: Camera,
}

#[pymethods]
impl ColmapCamera {
    #[new]
    fn new(id: u32, model: String, size: (u32, u32), params: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (width, height) = crate::helpers::size("size", size)?;
        let params = read::<f64>("params", params, "(N,)")?.data;
        if !params.iter().all(|p| p.is_finite()) {
            return Err(value_error("params", "expected finite values"));
        }
        let needed = colmap::camera_model_params(&model)
            .ok_or_else(|| value_error("model", format!("COLMAP has no camera model '{model}'")))?;
        if params.len() != needed {
            let got = params.len();
            return Err(value_error(
                "params",
                format!("{model} has {needed} parameters, got {got}"),
            ));
        }
        let inner = Camera {
            id,
            model,
            width,
            height,
            params,
            intrinsics: None, // no writer looks at it
        };
        if pinhole_part(&inner).is_some_and(|k| k.m11 <= 0.0 || k.m22 <= 0.0) {
            return Err(value_error("params", "expected a positive focal length"));
        }
        Ok(Self { inner })
    }

    /// The number by which images refer to the camera.
    #[getter]
    fn id(&self) -> u32 {
        self.inner.id
    }

    /// COLMAP's name of the camera model.
    #[getter]
    fn model(&self) -> &str {
        &self.inner.model
    }

    /// (width, height) of the images.
    #[getter]
    fn size(&self) -> (u32, u32) {
        (self.inner.width, self.inner.height)
    }

    /// The parameters in COLMAP's order, (N,) float64.
    #[getter]
    fn params<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        array1(py, self.inner.params.clone())
    }

    /// The camera matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], (3, 3) float64, or None for a
    /// model without one. The principal point is counted as COLMAP does.
    #[getter]
    fn camera_matrix<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        pinhole_part(&self.inner)
            .map(|k| matrix_to_py(py, &k))
            .transpose()
    }

    fn __repr__(&self) -> String {
        let Camera {
            id,
            model,
            width,
            height,
            ..
        } = &self.inner;
        format!("ColmapCamera({id}, {model}, {width} x {height})")
    }
}

/// The camera matrix in the parameters of the models that begin with one: a single focal length
/// for the SIMPLE and RADIAL ones, two for the others.
fn pinhole_part(camera: &Camera) -> Option<Matrix3<f64>> {
    let model = camera.model.as_str();
    let (fx, fy, cx, cy) = match camera.params[..] {
        _ if model == "EQUIRECTANGULAR" => return None,
        [f, cx, cy, ..] if model.starts_with("SIMPLE_") || model.starts_with("RADIAL") => {
            (f, f, cx, cy)
        }
        [fx, fy, cx, cy, ..] => (fx, fy, cx, cy),
        _ => return None,
    };
    Some(Matrix3::new(fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0))
}

/// An image of a COLMAP model: where its camera was, and its keypoints.
///
/// Args:
///     id: the number of the image.
///     name: the file name, relative to the folder of the images.
///     camera_id: which camera took it.
///     world_to_camera: (4, 4) float64, as `sfm.Reconstruction.poses` has it.
///     keypoints: (K, 2) float64 pixels, counted as COLMAP does: see ColmapCamera.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> io.ColmapImage(7, "a.jpg", 1, np.eye(4), np.array([[10.5, 20.5]]))
///     ColmapImage(7, 'a.jpg', 1 keypoints)
#[pyclass(module = "cv_native.io", frozen)]
#[derive(Clone)]
pub struct ColmapImage {
    inner: Image,
}

#[pymethods]
impl ColmapImage {
    #[new]
    #[pyo3(signature = (id, name, camera_id, world_to_camera, keypoints=None))]
    fn new(
        id: u32,
        name: String,
        camera_id: u32,
        world_to_camera: &Bound<'_, PyAny>,
        keypoints: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if name.trim().is_empty() || name.contains(['\0', '\n', '\r']) {
            return Err(value_error("name", "expected the name of a file"));
        }
        let keypoints = keypoints
            .map(|k| points_f64::<2>("keypoints", k))
            .transpose()?
            .unwrap_or_default();
        Ok(Self {
            inner: Image {
                id,
                pose: pose("world_to_camera", world_to_camera)?.inverse(),
                camera_id,
                name,
                points2d: keypoints
                    .iter()
                    .map(|p| Point2D {
                        x: p.x,
                        y: p.y,
                        point3d_id: -1,
                    })
                    .collect(),
            },
        })
    }

    /// The number of the image.
    #[getter]
    fn id(&self) -> u32 {
        self.inner.id
    }

    /// The file name, relative to the folder of the images.
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// Which camera took the image.
    #[getter]
    fn camera_id(&self) -> u32 {
        self.inner.camera_id
    }

    /// The world-to-camera transform, (4, 4) float64.
    #[getter]
    fn world_to_camera<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        matrix_to_py(py, &self.inner.pose.inverse().matrix())
    }

    /// The keypoints, (K, 2) float64 pixels, counted as COLMAP does.
    #[getter]
    fn keypoints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows(py, self.inner.points2d.iter().map(|p| [p.x, p.y]))
    }

    /// The id of the point that each keypoint sees, (K,) int64, or -1.
    #[getter]
    fn point_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let ids = self.inner.points2d.iter().map(|p| p.point3d_id);
        array1(py, ids.collect())
    }

    fn __repr__(&self) -> String {
        let Image {
            id, name, points2d, ..
        } = &self.inner;
        format!("ColmapImage({id}, '{name}', {} keypoints)", points2d.len())
    }
}

/// Cameras, images and points, as COLMAP and the trainers of Gaussian splatting exchange them.
///
/// Args:
///     cameras: a sequence of ColmapCamera.
///     images: a sequence of ColmapImage.
///     points: (P, 3) float64 or float32.
///     colors: (P, 3) uint8 RGB. Black when omitted.
///     errors: (P,) float64, the mean reprojection error in pixels. Zero when omitted.
///     point_ids: (P,) int64. 1 to P when omitted.
///     observations: (O, 3) int64, which keypoint sees which point: the row of the point, the id
///         of the image and the index of the keypoint. It sets the `point_ids` of the images; those
///         that they have from another model are forgotten.
///
/// Get one from `read_colmap`, or make one from the result of `sfm.map_views` and give it to
/// `write_colmap`. `len()` is the number of points.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> camera = io.ColmapCamera(1, "PINHOLE", (640, 480), np.array([500.0, 500, 320, 240]))
///     >>> image = io.ColmapImage(7, "a.jpg", 1, np.eye(4), np.array([[320.0, 240]]))
///     >>> model = io.ColmapModel(
///     ...     [camera], [image], np.array([[0, 0, 5.0]]), observations=np.array([[0, 7, 0]])
///     ... )
///     >>> model.images[7].point_ids
///     array([1])
#[pyclass(module = "cv_native.io", frozen)]
pub struct ColmapModel {
    cameras: Vec<Py<ColmapCamera>>,
    images: Vec<Py<ColmapImage>>,
    points: Vec<Point3D>,
}

#[pymethods]
impl ColmapModel {
    #[new]
    #[pyo3(signature = (cameras, images, points, *, colors=None, errors=None, point_ids=None,
                        observations=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        cameras: Vec<Py<ColmapCamera>>,
        images: Vec<PyRef<'_, ColmapImage>>,
        points: &Bound<'_, PyAny>,
        colors: Option<&Bound<'_, PyAny>>,
        errors: Option<&Bound<'_, PyAny>>,
        point_ids: Option<&Bound<'_, PyAny>>,
        observations: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let camera_ids = distinct("cameras", cameras.iter().map(|c| c.get().inner.id))?;
        let mut images: Vec<Image> = images.iter().map(|i| i.inner.clone()).collect();
        // Images of another model still name its points.
        for keypoint in images.iter_mut().flat_map(|i| &mut i.points2d) {
            keypoint.point3d_id = -1;
        }
        distinct("images", images.iter().map(|i| i.id))?;
        if let Some(image) = images.iter().find(|i| !camera_ids.contains(&i.camera_id)) {
            let (id, camera) = (image.id, image.camera_id);
            return Err(value_error(
                "images",
                format!("image {id} has no camera {camera}"),
            ));
        }

        let positions = points_f64::<3>("points", points)?;
        let n = positions.len();
        let colors = match colors {
            Some(colors) => read::<u8>("colors", colors, "(P, 3)")?.data,
            None => vec![0; 3 * n],
        };
        let errors = match errors {
            Some(errors) => read::<f64>("errors", errors, "(P,)")?.data,
            None => vec![0.0; n],
        };
        let ids = match point_ids {
            Some(ids) => read::<i64>("point_ids", ids, "(P,)")?.data,
            None => (1..=n as i64).collect(),
        };
        same_length("colors", colors.len() / 3, n)?;
        same_length("errors", errors.len(), n)?;
        if let Some(bad) = errors.iter().find(|e| !e.is_finite()) {
            return Err(value_error(
                "errors",
                format!("expected finite values, got {bad}"),
            ));
        }
        same_length("point_ids", ids.len(), n)?;
        if let Some(bad) = ids.iter().find(|&&id| id < 0) {
            return Err(value_error(
                "point_ids",
                format!("expected 0 or more, got {bad}"),
            ));
        }
        distinct("point_ids", ids.iter().copied())?;
        let mut points: Vec<Point3D> = positions
            .into_iter()
            .zip(colors.as_chunks::<3>().0)
            .zip(ids.iter().zip(errors))
            .map(|((position, &color), (&id, error))| Point3D {
                id: id as u64,
                position,
                color,
                error,
                track: Vec::new(),
            })
            .collect();

        if let Some(observations) = observations {
            let observations = read::<i64>("observations", observations, "(O, 3)")?.data;
            link(&mut images, &mut points, observations.as_chunks::<3>().0)?;
        }
        Ok(Self {
            cameras,
            images: wrap(py, images)?,
            points,
        })
    }

    /// The cameras by their id, a dict of int to ColmapCamera.
    #[getter]
    fn cameras<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let all = PyDict::new(py);
        for camera in &self.cameras {
            all.set_item(camera.get().inner.id, camera)?;
        }
        Ok(all)
    }

    /// The images by their id, a dict of int to ColmapImage.
    #[getter]
    fn images<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let all = PyDict::new(py);
        for image in &self.images {
            all.set_item(image.get().inner.id, image)?;
        }
        Ok(all)
    }

    /// The points, (P, 3) float64.
    #[getter]
    fn points<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        rows(py, self.points.iter().map(|p| p.position.into()))
    }

    /// The colors of the points, (P, 3) uint8 RGB.
    #[getter]
    fn colors<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u8>>> {
        rows(py, self.points.iter().map(|p| p.color))
    }

    /// The mean reprojection error of each point in pixels, (P,) float64.
    #[getter]
    fn errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        array1(py, self.points.iter().map(|p| p.error).collect())
    }

    /// The ids of the points, (P,) int64.
    #[getter]
    fn point_ids<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        array1(py, self.points.iter().map(|p| p.id as i64).collect())
    }

    /// Which keypoint sees which point, (O, 3) int64: the row of the point in `points`, the id of
    /// the image, and the index of the keypoint in it.
    #[getter]
    fn observations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let points = self.points.iter().enumerate();
        let all = points.flat_map(|(row, p)| {
            p.track
                .iter()
                .map(move |&(image, keypoint)| [row as i64, image.into(), keypoint.into()])
        });
        rows(py, all)
    }

    fn __len__(&self) -> usize {
        self.points.len()
    }

    fn __repr__(&self) -> String {
        format!(
            "ColmapModel({} cameras, {} images, {} points)",
            self.cameras.len(),
            self.images.len(),
            self.points.len()
        )
    }
}

/// Every image as a Python object of its own, so that looking one up copies nothing.
fn wrap(py: Python<'_>, images: Vec<Image>) -> PyResult<Vec<Py<ColmapImage>>> {
    let images = images.into_iter();
    images
        .map(|inner| Py::new(py, ColmapImage { inner }))
        .collect()
}

fn distinct<T: std::hash::Hash + Eq + Copy + std::fmt::Display>(
    name: &str,
    ids: impl Iterator<Item = T>,
) -> PyResult<HashSet<T>> {
    let mut seen = HashSet::new();
    for id in ids {
        if !seen.insert(id) {
            return Err(value_error(name, format!("the id {id} is there twice")));
        }
    }
    Ok(seen)
}

/// Note every observation at its point and at its keypoint.
fn link(images: &mut [Image], points: &mut [Point3D], observations: &[[i64; 3]]) -> PyResult<()> {
    let rows: HashMap<i64, usize> = images
        .iter()
        .enumerate()
        .map(|(row, image)| (image.id.into(), row))
        .collect();
    for (i, &[row, image_id, keypoint]) in observations.iter().enumerate() {
        let wrong = |what: String| value_error("observations", format!("row {i}: {what}"));
        let point = usize::try_from(row)
            .ok()
            .and_then(|row| points.get_mut(row))
            .ok_or_else(|| wrong(format!("there is no point {row}")))?;
        let image = rows
            .get(&image_id)
            .map(|&row| &mut images[row])
            .ok_or_else(|| wrong(format!("there is no image {image_id}")))?;
        let seen = usize::try_from(keypoint)
            .ok()
            .and_then(|k| image.points2d.get_mut(k))
            .ok_or_else(|| wrong(format!("image {image_id} has no keypoint {keypoint}")))?;
        if seen.point3d_id >= 0 {
            return Err(wrong(format!(
                "keypoint {keypoint} of image {image_id} already sees another point"
            )));
        }
        seen.point3d_id = point.id as i64;
        point.track.push((image.id, keypoint as u32));
    }
    Ok(())
}

const PARTS: [&str; 3] = ["cameras", "images", "points3D"];

/// Read a COLMAP model.
///
/// Args:
///     path: the folder with cameras.bin, images.bin and points3D.bin, or with the same three as
///         .txt. COLMAP calls it sparse/0. The binary files are read if both are there.
///
/// Returns:
///     A ColmapModel.
///
/// Raises:
///     OSError: a file cannot be read; FileNotFoundError if there is no model.
///     ValueError: a file is damaged.
///
/// Example:
///     >>> import tempfile
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> camera = io.ColmapCamera(1, "PINHOLE", (640, 480), np.array([500.0, 500, 320, 240]))
///     >>> model = io.ColmapModel([camera], [], np.zeros((4, 3)))
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     io.write_colmap(folder, model)
///     ...     io.read_colmap(folder)
///     ColmapModel(1 cameras, 0 images, 4 points)
#[pyfunction]
fn read_colmap(py: Python<'_>, path: PathBuf) -> PyResult<ColmapModel> {
    let ending = ["bin", "txt"]
        .into_iter()
        .find(|ending| path.join(format!("cameras.{ending}")).is_file())
        .ok_or_else(|| {
            PyFileNotFoundError::new_err(format!(
                "no COLMAP model in '{}': neither cameras.bin nor cameras.txt is there",
                path.display()
            ))
        })?;
    let [cameras, images, points] = PARTS.map(|part| path.join(format!("{part}.{ending}")));
    for part in [&cameras, &images, &points] {
        super::open(part)?;
    }
    let (cameras, images, points) = run(py, "read_colmap", || {
        let named = |path: &Path, e: cv_core::Error| super::unreadable(e.into(), path);
        Ok(if ending == "bin" {
            (
                colmap::read_cameras_binary(&cameras).map_err(|e| named(&cameras, e))?,
                colmap::read_images_binary(&images).map_err(|e| named(&images, e))?,
                colmap::read_points3d_binary(&points).map_err(|e| named(&points, e))?,
            )
        } else {
            (
                colmap::read_cameras_text(&cameras).map_err(|e| named(&cameras, e))?,
                colmap::read_images_text(&images).map_err(|e| named(&images, e))?,
                colmap::read_points3d_text(&points).map_err(|e| named(&points, e))?,
            )
        })
    })?;
    Ok(ColmapModel {
        cameras: cameras
            .into_iter()
            .map(|inner| Py::new(py, ColmapCamera { inner }))
            .collect::<PyResult<_>>()?,
        images: wrap(py, images)?,
        points,
    })
}

/// Write a COLMAP model: the files cameras, images and points3D.
///
/// Args:
///     path: a folder that exists. Files of the same names in it are replaced.
///     model: ColmapModel.
///     ascii: write .txt files instead of .bin.
///
/// Files of the other form stay where they are. A folder with an older .bin model needs a
/// different place for the .txt files, because `read_colmap` and COLMAP prefer .bin. The rigs and
/// frames files of COLMAP 3.12 and later are not written, nor read by `read_colmap`: do not leave
/// those of another model in the folder.
///
/// Example:
///     >>> import os, tempfile
///     >>> import numpy as np
///     >>> from cv_native import io
///     >>> model = io.ColmapModel([], [], np.zeros((1, 3)))
///     >>> with tempfile.TemporaryDirectory() as folder:
///     ...     io.write_colmap(folder, model, ascii=True)
///     ...     sorted(os.listdir(folder))
///     ['cameras.txt', 'images.txt', 'points3D.txt']
#[pyfunction]
#[pyo3(signature = (path, model, *, ascii=false))]
fn write_colmap(
    py: Python<'_>,
    path: PathBuf,
    model: PyRef<'_, ColmapModel>,
    ascii: bool,
) -> PyResult<()> {
    const WHAT: &str = "write_colmap";
    let cameras: Vec<Camera> = model
        .cameras
        .iter()
        .map(|c| c.get().inner.clone())
        .collect();
    let images: Vec<Image> = model.images.iter().map(|i| i.get().inner.clone()).collect();
    let points = &model.points;
    let ending = if ascii { "txt" } else { "bin" };
    let [to_cameras, to_images, to_points] =
        PARTS.map(|part| path.join(format!("{part}.{ending}")));
    write_path(py, WHAT, &to_cameras, |to| {
        Ok(match ascii {
            true => colmap::write_cameras_text(to, &cameras),
            false => colmap::write_cameras_binary(to, &cameras),
        }?)
    })?;
    write_path(py, WHAT, &to_images, |to| {
        Ok(match ascii {
            true => colmap::write_images_text(to, &images),
            false => colmap::write_images_binary(to, &images),
        }?)
    })?;
    write_path(py, WHAT, &to_points, |to| {
        Ok(match ascii {
            true => colmap::write_points3d_text(to, points),
            false => colmap::write_points3d_binary(to, points),
        }?)
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ColmapCamera>()?;
    m.add_class::<ColmapImage>()?;
    m.add_class::<ColmapModel>()?;
    functions!(m, read_colmap, write_colmap);
    Ok(())
}
