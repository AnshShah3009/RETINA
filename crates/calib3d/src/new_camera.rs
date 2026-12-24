//! Camera matrices for undistorted images: which part of the scene to show,
//! and at which scale.
//!
//! The formulas follow OpenCV's `modules/geometry/src/calibration_base.cpp`,
//! `pinhole.cpp` and `fisheye.cpp` (Apache-2.0).

use crate::Result;
use cv_core::{CameraIntrinsics, Error, FisheyeDistortion, LensModel, Rect};
use nalgebra::{Matrix3, Point2};

/// The camera matrix that shows, after undistortion, only valid pixels
/// (`alpha = 0`), every pixel of the source (`alpha = 1`), or a blend.
///
/// Also returns the rectangle of the new image that holds only valid pixels.
/// Pass the matrix as `new_intrinsics` to
/// [`undistort_image`](crate::undistort_image) or
/// [`init_undistort_rectify_map`](crate::init_undistort_rectify_map).
///
/// `new_size` is the size of the undistorted image, by default `image_size`.
/// With `center_principal_point` the principal point is the centre of the new
/// image and both focal lengths change by one factor, so the pixel aspect ratio
/// stays.
///
/// Undistortion here runs until it converges. `cv::getOptimalNewCameraMatrix`
/// stops after five steps, so the results differ for a strong lens. The
/// rectangle counts the pixels whose centres are valid, as OpenCV's 5.x branch
/// does; release 5.1.0 rounds it and loses the last row and column.
///
/// # Errors
/// An `alpha` outside 0 to 1, an image less than two pixels wide or high, focal
/// lengths that are zero or not finite, or a lens model without an inverse on
/// the image border.
///
/// # Example
/// ```
/// use cv_calib3d::get_optimal_new_camera_matrix;
/// use cv_core::{CameraIntrinsics, Distortion};
///
/// let k = CameraIntrinsics::new(600.0, 590.0, 330.0, 235.0, 640, 480);
/// let barrel = Distortion::new(-0.2, 0.05, 0.0, 0.0, 0.0);
/// let (all, valid) =
///     get_optimal_new_camera_matrix(&k, &barrel, (640, 480), 1.0, None, false).unwrap();
/// // Showing everything needs a wider view, with an invalid border.
/// assert!(all.fx < k.fx && valid.w < 640.0);
/// ```
pub fn get_optimal_new_camera_matrix<L: LensModel>(
    intrinsics: &CameraIntrinsics,
    lens: &L,
    image_size: (u32, u32),
    alpha: f64,
    new_size: Option<(u32, u32)>,
    center_principal_point: bool,
) -> Result<(CameraIntrinsics, Rect)> {
    let new_size = new_size.unwrap_or(image_size);
    require_camera(intrinsics)?;
    if !(0.0..=1.0).contains(&alpha) {
        return Err(Error::InvalidInput(format!(
            "alpha must be between 0 and 1, got {alpha}"
        )));
    }
    for (width, height) in [image_size, new_size] {
        if width < 2 || height < 2 {
            return Err(Error::InvalidInput(format!(
                "the images must be at least 2x2, got {width}x{height}"
            )));
        }
    }

    let (inner, outer) = undistorted_border(intrinsics, lens, image_size, &Matrix3::identity())?;
    let last = [f64::from(new_size.0) - 1.0, f64::from(new_size.1) - 1.0];
    // Focal lengths and principal point.
    let (f, c) = if center_principal_point {
        let center = last.map(|v| 0.5 * v);
        // How far the image reaches from the axis, in units of the view's half.
        let reach = |b: &Bounds| {
            let f = [intrinsics.fx, intrinsics.fy];
            [0, 1].map(|i| {
                (
                    center[i] / (-b.min[i] * f[i]),
                    center[i] / (b.max[i] * f[i]),
                )
            })
        };
        let [x, y] = reach(&inner);
        let fill = x.0.max(x.1).max(y.0).max(y.1);
        let [x, y] = reach(&outer);
        let show_all = x.0.min(x.1).min(y.0).min(y.1);
        let scale = fill * (1.0 - alpha) + show_all * alpha;
        ([intrinsics.fx * scale, intrinsics.fy * scale], center)
    } else {
        // Blend the matrices that map each rectangle onto the new image.
        let fit = |b: &Bounds| [0, 1].map(|i| last[i] / (b.max[i] - b.min[i]));
        let (near, far) = (fit(&inner), fit(&outer));
        let blend = |a: f64, b: f64| a * (1.0 - alpha) + b * alpha;
        (
            [0, 1].map(|i| blend(near[i], far[i])),
            [0, 1].map(|i| blend(-near[i] * inner.min[i], -far[i] * outer.min[i])),
        )
    };
    let camera = CameraIntrinsics::new(f[0], f[1], c[0], c[1], new_size.0, new_size.1);
    // A principal point outside the image makes the centred formula meaningless.
    if !(f.iter().chain(&c).all(|v| v.is_finite()) && f[0] > 0.0 && f[1] > 0.0) {
        return Err(Error::AlgorithmError(
            "the undistorted image has no rectangle to fit".into(),
        ));
    }

    let valid = valid_part(&inner, f, c, new_size);
    Ok((camera, valid))
}

/// `intrinsics` for an image of `image_size`, with the principal point moved to
/// the centre of the image when `center_principal_point` is set.
///
/// ```
/// use cv_calib3d::default_new_camera_matrix;
/// use cv_core::CameraIntrinsics;
///
/// let k = CameraIntrinsics::new(600.0, 590.0, 330.0, 235.0, 640, 480);
/// let centred = default_new_camera_matrix(&k, (640, 480), true);
/// assert_eq!((centred.fx, centred.cx, centred.cy), (600.0, 319.5, 239.5));
/// ```
pub fn default_new_camera_matrix(
    intrinsics: &CameraIntrinsics,
    image_size: (u32, u32),
    center_principal_point: bool,
) -> CameraIntrinsics {
    let mut camera = *intrinsics;
    (camera.width, camera.height) = image_size;
    if center_principal_point {
        camera.cx = (f64::from(image_size.0) - 1.0) * 0.5;
        camera.cy = (f64::from(image_size.1) - 1.0) * 0.5;
    }
    camera
}

/// The camera matrix for an undistorted fisheye image, as
/// `cv::fisheye::estimateNewCameraMatrixForUndistortRectify` finds it.
///
/// It measures the image at the middle of each side, so it also serves lenses
/// whose corners have no place in an undistorted image. `balance` goes from 0,
/// only valid pixels, to 1, all of them. `fov_scale` widens the field of view.
///
/// # Errors
/// A `balance` outside 0 to 1, a `fov_scale` that is not positive, an empty
/// image, focal lengths that are zero or not finite, or a side of the image
/// that the lens sees at 90 degrees or more from the axis.
///
/// ```
/// use cv_calib3d::fisheye_new_camera_matrix;
/// use cv_core::{CameraIntrinsics, FisheyeDistortion};
/// use nalgebra::Matrix3;
///
/// let k = CameraIntrinsics::new(300.0, 300.0, 320.0, 240.0, 640, 480);
/// let lens = FisheyeDistortion::new(0.02, 0.0, 0.0, 0.0);
/// let estimate = |balance| {
///     fisheye_new_camera_matrix(&k, &lens, (640, 480), &Matrix3::identity(), balance, None, 1.0)
///         .unwrap()
/// };
/// assert!(estimate(1.0).fx < estimate(0.0).fx);
/// ```
pub fn fisheye_new_camera_matrix(
    intrinsics: &CameraIntrinsics,
    lens: &FisheyeDistortion,
    image_size: (u32, u32),
    rectification: &Matrix3<f64>,
    balance: f64,
    new_size: Option<(u32, u32)>,
    fov_scale: f64,
) -> Result<CameraIntrinsics> {
    require_camera(intrinsics)?;
    if !(0.0..=1.0).contains(&balance) || !(fov_scale > 0.0 && fov_scale.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "balance must be between 0 and 1 and fov_scale positive, got {balance} and {fov_scale}"
        )));
    }
    let new_size = new_size.unwrap_or(image_size);
    if [image_size.0, image_size.1, new_size.0, new_size.1].contains(&0) {
        return Err(Error::InvalidInput("the images must not be empty".into()));
    }
    let (w, h) = (f64::from(image_size.0), f64::from(image_size.1));
    let (half_w, half_h) = (f64::from(image_size.0 / 2), f64::from(image_size.1 / 2));
    let aspect = intrinsics.fx / intrinsics.fy;
    let mut sides = [[0.0; 2]; 4];
    for (side, pixel) in
        sides
            .iter_mut()
            .zip([[half_w, 0.0], [w, half_h], [half_w, h], [0.0, half_h]])
    {
        let p = ideal(intrinsics, lens, pixel)?;
        let [x, y] = turned(rectification, p)?;
        *side = [x, y * aspect];
    }
    let bounds = Bounds::around(&sides);
    let mean = [0, 1].map(|i| sides.iter().map(|p| p[i]).sum::<f64>() / 4.0);
    let half = [0.5 * w, 0.5 * h * aspect];
    let fits = [0, 1].map(|i| {
        let (a, b) = (
            half[i] / (mean[i] - bounds.min[i]),
            half[i] / (bounds.max[i] - mean[i]),
        );
        (a.min(b), a.max(b))
    });
    let smallest = fits[0].0.min(fits[1].0);
    let largest = fits[0].1.max(fits[1].1);
    let f = (balance * smallest + (1.0 - balance) * largest) / fov_scale;
    if !(f > 0.0 && f.is_finite()) {
        return Err(Error::AlgorithmError(
            "the undistorted image has no extent to fit".into(),
        ));
    }
    let (sx, sy) = (
        f64::from(new_size.0) / w,
        f64::from(new_size.1) / h / aspect,
    );
    Ok(CameraIntrinsics::new(
        f * sx,
        f * sy,
        (half[0] - mean[0] * f) * sx,
        (half[1] - mean[1] * f) * sy,
        new_size.0,
        new_size.1,
    ))
}

pub(crate) fn require_camera(k: &CameraIntrinsics) -> Result<()> {
    let finite = [k.fx, k.fy, k.cx, k.cy].iter().all(|v| v.is_finite());
    if !finite || k.fx.abs() <= 1e-12 || k.fy.abs() <= 1e-12 {
        return Err(Error::InvalidInput(
            "the camera matrix must be finite, with non-zero focal lengths".into(),
        ));
    }
    Ok(())
}

/// The normalised, undistorted coordinates of a pixel.
pub(crate) fn ideal<L: LensModel>(
    k: &CameraIntrinsics,
    lens: &L,
    pixel: [f64; 2],
) -> Result<Point2<f64>> {
    lens.undistort((pixel[0] - k.cx) / k.fx, (pixel[1] - k.cy) / k.fy)
        .map(|(x, y)| Point2::new(x, y))
        .ok_or_else(|| {
            Error::AlgorithmError(format!(
                "the lens model has no inverse at pixel ({}, {})",
                pixel[0], pixel[1]
            ))
        })
}

/// The pixels of an image of `size` that a camera with these focal lengths and
/// this principal point fills with what lies within `inner`.
pub(crate) fn valid_part(inner: &Bounds, f: [f64; 2], c: [f64; 2], size: (u32, u32)) -> Rect {
    let pixels = [f64::from(size.0), f64::from(size.1)];
    let mut from = [0.0; 2];
    let mut size = [0.0; 2];
    for i in 0..2 {
        let (low, high) = (inner.min[i] * f[i] + c[i], inner.max[i] * f[i] + c[i]);
        let pixels = pixels[i];
        // Room for the round trip through the matrix, for edges that lie on a
        // pixel centre.
        let slack = [1.0, pixels, c[i].abs(), low.abs(), high.abs()]
            .into_iter()
            .fold(0.0, f64::max)
            * 64.0
            * f64::EPSILON;
        from[i] = (low - slack).ceil().max(0.0);
        size[i] = (high + slack).floor().min(pixels - 1.0) + 1.0 - from[i];
    }
    if size[0] > 0.0 && size[1] > 0.0 {
        Rect::new(
            from[0] as f32,
            from[1] as f32,
            size[0] as f32,
            size[1] as f32,
        )
    } else {
        Rect::default()
    }
}

/// Where a point is for a camera turned by `rotation`.
pub(crate) fn turned(rotation: &Matrix3<f64>, p: Point2<f64>) -> Result<[f64; 2]> {
    let r = rotation * nalgebra::Vector3::new(p.x, p.y, 1.0);
    if !(r.z > 0.0) {
        return Err(Error::AlgorithmError(
            "the rectified camera does not see the whole image".into(),
        ));
    }
    Ok([r.x / r.z, r.y / r.z])
}

/// A rectangle in normalised coordinates.
pub(crate) struct Bounds {
    pub min: [f64; 2],
    pub max: [f64; 2],
}

impl Bounds {
    fn around(points: &[[f64; 2]]) -> Self {
        let mut b = Self {
            min: [f64::INFINITY; 2],
            max: [f64::NEG_INFINITY; 2],
        };
        for p in points {
            for i in 0..2 {
                b.min[i] = b.min[i].min(p[i]);
                b.max[i] = b.max[i].max(p[i]);
            }
        }
        b
    }
}

/// The rectangles inside and around the undistorted image border, in
/// normalised coordinates of a camera turned by `rotation`. The border is
/// sampled at nine points a side.
pub(crate) fn undistorted_border<L: LensModel>(
    k: &CameraIntrinsics,
    lens: &L,
    size: (u32, u32),
    rotation: &Matrix3<f64>,
) -> Result<(Bounds, Bounds)> {
    const N: usize = 9;
    let last = [f64::from(size.0) - 1.0, f64::from(size.1) - 1.0];
    let mut points = Vec::with_capacity(4 * (N - 1));
    let mut inner = Bounds {
        min: [f64::NEG_INFINITY; 2],
        max: [f64::INFINITY; 2],
    };
    for y in 0..N {
        for x in 0..N {
            let grid = [x, y];
            if !grid.iter().any(|&g| g == 0 || g == N - 1) {
                continue;
            }
            let pixel = [0, 1].map(|i| grid[i] as f64 * (last[i] / (N - 1) as f64));
            let p = turned(rotation, ideal(k, lens, pixel)?)?;
            for i in 0..2 {
                if grid[i] == 0 {
                    inner.min[i] = inner.min[i].max(p[i]);
                } else if grid[i] == N - 1 {
                    inner.max[i] = inner.max[i].min(p[i]);
                }
            }
            points.push(p);
        }
    }
    Ok((inner, Bounds::around(&points)))
}
