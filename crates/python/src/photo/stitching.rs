//! `cv_native.photo.Stitcher` and its results.

use cv_photo::{
    Blender, ExposureCompensation, FocalLength, Panorama, Projection, SeamFinder, StitchAlignment,
    StitchCamera, StitchMotion, Stitcher,
};
use image::RgbImage;
use nalgebra::Matrix3;
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;

use crate::helpers::{
    array1, choice, gray_to_py, index_array, points2, positive, read_rgb, require, rgb_to_py, rows,
    run, value_error,
};

fn read_images(images: &[Bound<'_, PyAny>]) -> PyResult<Vec<RgbImage>> {
    require("images", images.len(), images.len() >= 2, "at least 2")?;
    images
        .iter()
        .enumerate()
        .map(|(i, image)| read_rgb(&format!("images[{i}]"), image))
        .collect()
}

/// Read `focal_length`: a number, "shared" or None.
fn read_focal(value: Option<&Bound<'_, PyAny>>) -> PyResult<FocalLength> {
    let Some(value) = value else {
        return Ok(FocalLength::PerImage);
    };
    if let Ok(name) = value.extract::<String>() {
        return choice(
            "focal_length",
            &name,
            &[
                ("per_image", FocalLength::PerImage),
                ("shared", FocalLength::Shared),
            ],
        );
    }
    let focal = value
        .extract::<f64>()
        .map_err(|_| value_error("focal_length", "expected a number, 'shared' or None"))?;
    Ok(FocalLength::Known(positive("focal_length", focal)?))
}

/// Joins overlapping images into a panorama or a mosaic, `cv2.Stitcher`.
///
/// Args:
///     mode: "panorama" for a camera that turned about its centre, `cv2.Stitcher_PANORAMA`, or
///         "scans" for pictures of a flat thing from straight above, `cv2.Stitcher_SCANS`.
///     projection: "spherical", "cylindrical" (one row of images) or "plane" (narrow views).
///         Scans have no use for it.
///     focal_length: the length in pixels if it is known, "shared" for one unknown length of all
///         images, None for one of each image.
///     level: turn the panorama such that the horizon is straight, OpenCV's wave correction.
///     exposure: "none", "gain", "channels" (gain of each colour), "blocks" (gains that vary
///         within an image), "channel_blocks", or None for "blocks" in panoramas and "none" in
///         scans.
///     seams: "graph_cut" goes around things that moved, "voronoi" is in the middle.
///     blend: "multiband", "feather" or "hard".
///     bands: levels of the multi-band blend; the coarsest structure is 2**bands pixels large.
///     feather_radius: half the width of the transition in pixels.
///     registration_megapixels: features are searched in images of at most this size.
///     seam_megapixels: exposure and seams are computed on images of at most this size.
///     output_megapixels: reduce the images to this size first; None keeps all detail.
///     features: upper limit on the features of one image.
///     confidence: how sure two images must be to overlap, `panoConfidenceThresh`.
///     match_window: match each image only with this many that follow it; None tries all pairs.
///
/// Example:
///     >>> import numpy as np
///     >>> from cv_native import photo
///     >>> page = np.random.default_rng(0).integers(0, 256, (20, 40, 3), np.uint8)
///     >>> page = page.repeat(10, axis=0).repeat(10, axis=1)
///     >>> mosaic = photo.Stitcher("scans").stitch([page[:, :250], page[:, 150:]])
///     >>> mosaic.image.shape
///     (200, 400, 3)
///     >>> mosaic.locate(1, np.array([[0.0, 0.0]])).round() + 0.0
///     array([[150.,   0.]])
#[pyclass(module = "cv_native.photo", name = "Stitcher", frozen)]
pub struct PyStitcher(Stitcher);

#[pymethods]
impl PyStitcher {
    #[new]
    #[pyo3(signature = (
        mode="panorama", *, projection="spherical", focal_length=None, level=true, exposure=None,
        seams="graph_cut", blend="multiband", bands=5, feather_radius=20,
        registration_megapixels=0.6, seam_megapixels=0.1, output_megapixels=None, features=1500,
        confidence=1.0, match_window=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        mode: &str,
        projection: &str,
        focal_length: Option<&Bound<'_, PyAny>>,
        level: bool,
        exposure: Option<&str>,
        seams: &str,
        blend: &str,
        bands: u32,
        feather_radius: u32,
        registration_megapixels: f64,
        seam_megapixels: f64,
        output_megapixels: Option<f64>,
        features: usize,
        confidence: f64,
        match_window: Option<usize>,
    ) -> PyResult<Self> {
        let preset = choice(
            "mode",
            mode,
            &[
                ("panorama", StitchMotion::Rotation),
                ("scans", StitchMotion::Similarity),
            ],
        )?;
        let preset = match preset {
            StitchMotion::Rotation => Stitcher::new(),
            StitchMotion::Similarity => Stitcher::scans(),
        };
        let projections = [
            ("spherical", Projection::Spherical),
            ("cylindrical", Projection::Cylindrical),
            ("plane", Projection::Plane),
        ];
        let exposures = [
            ("none", ExposureCompensation::None),
            ("gain", ExposureCompensation::Gain),
            ("channels", ExposureCompensation::Channels),
            ("blocks", ExposureCompensation::Blocks),
            ("channel_blocks", ExposureCompensation::ChannelBlocks),
        ];
        let finders = [
            ("graph_cut", SeamFinder::GraphCut),
            ("voronoi", SeamFinder::Voronoi),
        ];
        let radius = feather_radius;
        let blenders = [
            ("multiband", Blender::MultiBand { bands }),
            ("feather", Blender::Feather { radius }),
            ("hard", Blender::Hard),
        ];
        Ok(Self(Stitcher {
            projection: choice("projection", projection, &projections)?,
            focal: read_focal(focal_length)?,
            level,
            exposure: match exposure {
                Some(name) => choice("exposure", name, &exposures)?,
                None => preset.exposure,
            },
            seams: choice("seams", seams, &finders)?,
            blender: choice("blend", blend, &blenders)?,
            registration_megapixels: positive("registration_megapixels", registration_megapixels)?,
            seam_megapixels: positive("seam_megapixels", seam_megapixels)?,
            output_megapixels: output_megapixels
                .map(|size| positive("output_megapixels", size))
                .transpose()?,
            features: require("features", features, features > 0, "a positive number")?,
            confidence: positive("confidence", confidence)?,
            match_window: match_window
                .map(|n| require("match_window", n, n > 0, "a positive number"))
                .transpose()?,
            ..preset
        }))
    }

    /// Align the images and put them together.
    ///
    /// Images that do not belong to the largest group that overlaps are left out;
    /// `Panorama.alignment.images` says which are in.
    ///
    /// Args:
    ///     images: list of two or more (H, W, 3) uint8, all in RGB or all in BGR order.
    fn stitch(&self, py: Python<'_>, images: Vec<Bound<'_, PyAny>>) -> PyResult<PyPanorama> {
        let images = read_images(&images)?;
        let panorama = run(py, "Stitcher.stitch", || Ok(self.0.stitch(&images)?))?;
        Ok(PyPanorama(panorama))
    }

    /// Sort the images into panoramas: groups of two or more that overlap, the largest first.
    ///
    /// Args:
    ///     images: as for `stitch`.
    fn align(
        &self,
        py: Python<'_>,
        images: Vec<Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyStitchAlignment>> {
        let images = read_images(&images)?;
        let groups = run(py, "Stitcher.align", || Ok(self.0.align_all(&images)?))?;
        Ok(groups.into_iter().map(PyStitchAlignment).collect())
    }

    /// Put images together whose cameras are known.
    ///
    /// Args:
    ///     images: the images that were aligned, or other versions of the same sizes.
    ///     alignment: one of those that `align` returns.
    fn compose(
        &self,
        py: Python<'_>,
        images: Vec<Bound<'_, PyAny>>,
        alignment: &PyStitchAlignment,
    ) -> PyResult<PyPanorama> {
        let images = read_images(&images)?;
        let panorama = run(py, "Stitcher.compose", || {
            Ok(self.0.compose(&images, &alignment.0)?)
        })?;
        Ok(PyPanorama(panorama))
    }
}

/// The cameras of the images that belong together, from `Stitcher.align`.
#[pyclass(module = "cv_native.photo", name = "StitchAlignment", frozen)]
pub struct PyStitchAlignment(StitchAlignment);

impl PyStitchAlignment {
    fn matrices<'py>(
        &self,
        py: Python<'py>,
        f: impl Fn(&StitchCamera) -> &Matrix3<f64>,
    ) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let rows = |camera| <[[f64; 3]; 3]>::from(f(camera).transpose());
        let data: Vec<f64> = self.0.cameras.iter().flat_map(rows).flatten().collect();
        array1(py, data).reshape([self.0.cameras.len(), 3, 3])
    }
}

#[pymethods]
impl PyStitchAlignment {
    /// Which of the images these are, (N,) int64.
    #[getter]
    fn images<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        index_array(py, self.0.cameras.iter().map(|camera| camera.image))
    }

    /// The camera matrices, (N, 3, 3) float64. Identities for scans.
    #[getter]
    fn intrinsics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        self.matrices(py, |camera| &camera.intrinsics)
    }

    /// (N, 3, 3) float64: turns directions in each camera into directions in the panorama, x to
    /// the right, y down and z straight ahead. For scans the maps from pixels to the mosaic.
    #[getter]
    fn rotations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        self.matrices(py, |camera| &camera.rotation)
    }

    /// Root of the mean squared distance between matching features without outliers, in pixels.
    #[getter]
    fn rms_error(&self) -> f64 {
        self.0.rms_error
    }

    fn __repr__(&self) -> String {
        let images: Vec<usize> = self.0.cameras.iter().map(|camera| camera.image).collect();
        format!(
            "StitchAlignment(images={images:?}, rms_error={:.3})",
            self.0.rms_error
        )
    }
}

/// A finished panorama, from `Stitcher.stitch` and `Stitcher.compose`.
#[pyclass(module = "cv_native.photo", name = "Panorama", frozen)]
pub struct PyPanorama(Panorama);

#[pymethods]
impl PyPanorama {
    /// The picture, (H, W, 3) uint8, black where no image is. A copy.
    #[getter]
    fn image<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
        rgb_to_py(py, self.0.image.clone())
    }

    /// (H, W) uint8: 255 where an image is, 0 elsewhere.
    #[getter]
    fn mask<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u8>>> {
        gray_to_py(py, self.0.mask.clone())
    }

    /// The cameras it was made with.
    #[getter]
    fn alignment(&self) -> PyStitchAlignment {
        PyStitchAlignment(self.0.alignment.clone())
    }

    /// The largest rectangle without a black pixel, as (x, y, width, height).
    fn largest_rectangle(&self) -> (u32, u32, u32, u32) {
        self.0.largest_rectangle()
    }

    /// The picture cut to `largest_rectangle`.
    fn cropped<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
        rgb_to_py(py, self.0.cropped())
    }

    /// Where the panorama shows pixels of one of the images.
    ///
    /// Args:
    ///     image: index of the image in the list that was stitched.
    ///     xy: (N, 2) float64 pixels of it.
    ///
    /// Returns:
    ///     (N, 2) float64 pixels of the panorama; NaN for a pixel that a plane has no place for.
    fn locate<'py>(
        &self,
        py: Python<'py>,
        image: usize,
        xy: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let mut cameras = self.0.alignment.cameras.iter();
        if !cameras.any(|camera| camera.image == image) {
            let problem = format!("image {image} is not part of the panorama");
            return Err(value_error("image", problem));
        }
        let places = points2("xy", xy)?
            .into_iter()
            .map(|xy| self.0.locate(image, xy).unwrap_or([f64::NAN; 2]));
        rows(py, places)
    }

    fn __repr__(&self) -> String {
        let (w, h) = self.0.image.dimensions();
        let count = self.0.alignment.cameras.len();
        format!("Panorama({w} x {h} pixels, {count} images)")
    }
}
