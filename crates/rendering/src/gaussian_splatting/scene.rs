//! Photographs with known cameras: what a splat scene is trained from.
//!
//! [`SplatScene::from_colmap`] reads the folder layout of the 3DGS reference:
//!
//! ```text
//! <dir>/sparse/0/{cameras,images,points3D}.{bin,txt}
//! <dir>/images/<image name>
//! ```

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use cv_core::{
    CameraIntrinsicsF32, Error, ExtendedDistortion, FisheyeDistortion, LensModel, PointCloud,
    Result,
};
use cv_io::datasets::colmap;
use nalgebra::{Point3, Vector3};
use rayon::prelude::*;

use super::rasterize::Camera;

/// One photograph and the pinhole camera that took it.
#[derive(Clone, Debug)]
pub struct View {
    /// Name of the photograph in the reconstruction.
    pub name: String,
    /// The camera. Pixel `(0, 0)` has its centre at the coordinate `(0, 0)`.
    pub camera: Camera,
    /// RGB in row order, one entry per pixel of the camera.
    pub pixels: Vec<[u8; 3]>,
    /// `false` where the photograph says nothing, for example beside an image
    /// from which lens distortion was removed. `None` if all of it is valid.
    pub valid: Option<Vec<bool>>,
}

impl View {
    /// A view in which every pixel is valid.
    ///
    /// # Errors
    /// If `pixels` does not have one entry per pixel of the camera, or is empty.
    pub fn new(name: impl Into<String>, camera: Camera, pixels: Vec<[u8; 3]>) -> Result<Self> {
        let view = Self {
            name: name.into(),
            camera,
            pixels,
            valid: None,
        };
        view.check()?;
        Ok(view)
    }

    pub(super) fn check(&self) -> Result<()> {
        let size = self.camera.width as usize * self.camera.height as usize;
        let valid = self.valid.as_ref().map_or(size, Vec::len);
        if size == 0 || self.pixels.len() != size || valid != size {
            return Err(Error::DimensionMismatch(format!(
                "view '{}' has {} pixels and {valid} validity flags, its camera {}x{}",
                self.name,
                self.pixels.len(),
                self.camera.width,
                self.camera.height
            )));
        }
        if self.valid.as_ref().is_some_and(|v| !v.contains(&true)) {
            return Err(Error::InvalidInput(format!(
                "view '{}' has no valid pixel",
                self.name
            )));
        }
        Ok(())
    }
}

/// Which files [`SplatScene::from_colmap`] reads, and how.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColmapSceneOptions {
    /// Folder of the photographs; `<dir>/images` by default.
    pub images: Option<PathBuf>,
    /// Shrink the photographs by this whole factor, averaging the pixels.
    pub downscale: u32,
    /// Keep every n-th photograph, by name and starting with the first, out of
    /// the training and use it for testing. 0 trains on all of them. The usual
    /// split of the 3DGS papers is 8, the default.
    pub test_every: usize,
}

impl Default for ColmapSceneOptions {
    fn default() -> Self {
        Self {
            images: None,
            downscale: 1,
            test_every: 8,
        }
    }
}

/// Views to train on, views to test on, and a point cloud to start from.
#[derive(Clone, Debug)]
pub struct SplatScene {
    pub train: Vec<View>,
    pub test: Vec<View>,
    /// Points on the surfaces of the scene, with colours from 0 to 1.
    pub points: PointCloud,
}

impl SplatScene {
    /// Read a COLMAP reconstruction and its photographs.
    ///
    /// The model is looked for in `dir/sparse/0`, `dir/sparse` and `dir`, as
    /// `.bin` or as `.txt` files. A photograph may be smaller or larger than its
    /// camera in the model, which is then scaled. Lens distortion is removed;
    /// the cameras of the scene are plain pinholes with the focal lengths of the
    /// model. The camera models are `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`,
    /// `RADIAL`, `OPENCV`, `FULL_OPENCV`, `SIMPLE_FISHEYE`, `FISHEYE`,
    /// `SIMPLE_RADIAL_FISHEYE`, `RADIAL_FISHEYE` and `OPENCV_FISHEYE`.
    ///
    /// The unit of a reconstruction is arbitrary, so the cameras see from 0.01 to
    /// 100 times the [`extent`](Self::extent), and not from 0.01 to 100.
    ///
    /// # Errors
    /// If a file is missing or damaged, an image refers to a camera that is not
    /// in the model, or the camera model is not supported.
    ///
    /// # Example
    /// ```no_run
    /// use cv_rendering::gaussian_splatting::{ColmapSceneOptions, SplatScene};
    ///
    /// let options = ColmapSceneOptions { downscale: 4, ..Default::default() };
    /// let scene = SplatScene::from_colmap("garden", &options)?;
    /// println!("{} views to train on, {} to test on", scene.train.len(), scene.test.len());
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn from_colmap<P: AsRef<Path>>(dir: P, options: &ColmapSceneOptions) -> Result<Self> {
        let dir = dir.as_ref();
        let (cameras, mut images, points) = read_model(dir)?;
        let photos = options.images.clone().unwrap_or_else(|| dir.join("images"));
        let cameras: HashMap<u32, &colmap::Camera> = cameras.iter().map(|c| (c.id, c)).collect();
        images.sort_by(|a, b| a.name.cmp(&b.name));

        let views = images
            .par_iter()
            .map(|image| {
                let camera = cameras.get(&image.camera_id).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "image '{}' refers to camera {}, which is not in the model",
                        image.name, image.camera_id
                    ))
                })?;
                load_view(&photos, image, camera, options.downscale.max(1))
            })
            .collect::<Result<Vec<View>>>()?;

        let is_test = |i: usize| options.test_every > 0 && i.is_multiple_of(options.test_every);
        let (test, train): (Vec<_>, Vec<_>) = views
            .into_iter()
            .enumerate()
            .partition(|(i, _)| is_test(*i));
        let views = |list: Vec<(usize, View)>| list.into_iter().map(|(_, view)| view).collect();
        let mut scene = Self {
            train: views(train),
            test: views(test),
            points: PointCloud {
                points: points.iter().map(|p| p.position.cast()).collect(),
                colors: Some(
                    points
                        .iter()
                        .map(|p| Point3::from(p.color.map(|c| f32::from(c) / 255.0)))
                        .collect(),
                ),
                normals: None,
            },
        };
        let unit = scene.extent();
        if unit > 0.0 {
            for view in scene.train.iter_mut().chain(&mut scene.test) {
                let camera = view.camera.clone();
                view.camera = camera.with_depth_range(0.01 * unit, 100.0 * unit);
            }
        }
        Ok(scene)
    }

    /// Radius of the scene: 1.1 times the largest distance of a training camera
    /// from their mean, as in the 3DGS reference. Learning rates and splat sizes
    /// are relative to it.
    ///
    /// If all cameras are at one place, as in a panorama, it is the mean distance
    /// of the points from there.
    pub fn extent(&self) -> f32 {
        let centers = || self.train.iter().map(|view| view.camera.center());
        let sum: Vector3<f32> = centers().map(|c| c.coords).sum();
        let middle = Point3::from(sum / self.train.len().max(1) as f32);
        let radius = 1.1 * centers().map(|c| (c - middle).norm()).fold(0.0, f32::max);
        let points = &self.points.points;
        let distances: f32 = points.iter().map(|p| (p - middle).norm()).sum();
        let distance = distances / points.len().max(1) as f32;
        if radius > 1e-6 * distance {
            radius
        } else {
            distance
        }
    }
}

type ColmapModel = (
    Vec<colmap::Camera>,
    Vec<colmap::Image>,
    Vec<colmap::Point3D>,
);

/// Reads the model below `dir`; the binary form if both are there, like COLMAP.
fn read_model(dir: &Path) -> Result<ColmapModel> {
    for folder in [dir.join("sparse/0"), dir.join("sparse"), dir.to_path_buf()] {
        let file = |name: &str| folder.join(name);
        let complete = |extension: &str| {
            ["cameras", "images", "points3D"]
                .iter()
                .all(|name| file(&format!("{name}.{extension}")).is_file())
        };
        if complete("bin") {
            return Ok((
                colmap::read_cameras_binary(file("cameras.bin"))?,
                colmap::read_images_binary(file("images.bin"))?,
                colmap::read_points3d_binary(file("points3D.bin"))?,
            ));
        }
        if complete("txt") {
            return Ok((
                colmap::read_cameras_text(file("cameras.txt"))?,
                colmap::read_images_text(file("images.txt"))?,
                colmap::read_points3d_text(file("points3D.txt"))?,
            ));
        }
    }
    Err(Error::IoError(format!(
        "{}: no COLMAP model (cameras, images and points3D as .bin or .txt) here, \
         in sparse or in sparse/0",
        dir.display()
    )))
}

/// A COLMAP camera: focal lengths and principal point in COLMAP's coordinates,
/// where the first pixel spans 0 to 1, and the lens.
struct Optics {
    pinhole: [f64; 4],
    lens: Lens,
}

enum Lens {
    Pinhole,
    Perspective(ExtendedDistortion),
    Fisheye(FisheyeDistortion),
}

impl Lens {
    fn distort(&self, x: f64, y: f64) -> (f64, f64) {
        match self {
            Self::Pinhole => (x, y),
            Self::Perspective(lens) => lens.distort(x, y),
            Self::Fisheye(lens) => lens.distort(x, y),
        }
    }

    /// The distance from the axis, up to `farthest`, at which the lens model
    /// turns back. Fitted coefficients hold only as far as the photograph
    /// reaches; beyond, the polynomial may fall and show its middle again.
    fn turning_radius(&self, farthest: f64) -> f64 {
        let folds_within = |radius: f64| match self {
            Self::Pinhole => false,
            Self::Perspective(lens) => lens.folds_within(radius),
            Self::Fisheye(lens) => lens.folds_within(radius),
        };
        if !folds_within(farthest) {
            return farthest;
        }
        let (mut low, mut high) = (0.0, farthest);
        for _ in 0..50 {
            let middle = 0.5 * (low + high);
            if folds_within(middle) {
                high = middle;
            } else {
                low = middle;
            }
        }
        low
    }
}

/// The parameter lists of <https://colmap.github.io/cameras.html>.
fn optics(camera: &colmap::Camera) -> Result<Optics> {
    let perspective = |radial: [f64; 2], tangential: [f64; 2], more: [f64; 4]| {
        let mut c = [0.0; 14];
        c[..2].copy_from_slice(&radial);
        c[2..4].copy_from_slice(&tangential);
        c[4..8].copy_from_slice(&more);
        Lens::Perspective(ExtendedDistortion::from_coefficients(c))
    };
    let fisheye = |k: [f64; 4]| Lens::Fisheye(FisheyeDistortion::from_coefficients(k));
    let none = [0.0; 4];
    let (pinhole, lens) = match (camera.model.as_str(), camera.params.as_slice()) {
        ("SIMPLE_PINHOLE", &[f, cx, cy]) => ([f, f, cx, cy], Lens::Pinhole),
        ("PINHOLE", &[fx, fy, cx, cy]) => ([fx, fy, cx, cy], Lens::Pinhole),
        ("SIMPLE_RADIAL", &[f, cx, cy, k]) => {
            ([f, f, cx, cy], perspective([k, 0.0], [0.0; 2], none))
        }
        ("RADIAL", &[f, cx, cy, k1, k2]) => ([f, f, cx, cy], perspective([k1, k2], [0.0; 2], none)),
        ("OPENCV", &[fx, fy, cx, cy, k1, k2, p1, p2]) => {
            ([fx, fy, cx, cy], perspective([k1, k2], [p1, p2], none))
        }
        ("FULL_OPENCV", &[fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6]) => (
            [fx, fy, cx, cy],
            perspective([k1, k2], [p1, p2], [k3, k4, k5, k6]),
        ),
        ("SIMPLE_FISHEYE", &[f, cx, cy]) => ([f, f, cx, cy], fisheye(none)),
        ("FISHEYE", &[fx, fy, cx, cy]) => ([fx, fy, cx, cy], fisheye(none)),
        ("SIMPLE_RADIAL_FISHEYE", &[f, cx, cy, k]) => ([f, f, cx, cy], fisheye([k, 0.0, 0.0, 0.0])),
        ("RADIAL_FISHEYE", &[f, cx, cy, k1, k2]) => ([f, f, cx, cy], fisheye([k1, k2, 0.0, 0.0])),
        ("OPENCV_FISHEYE", &[fx, fy, cx, cy, k1, k2, k3, k4]) => {
            ([fx, fy, cx, cy], fisheye([k1, k2, k3, k4]))
        }
        (model, params) => {
            return Err(Error::InvalidInput(format!(
                "camera {}: the model {model} with {} parameters is not supported",
                camera.id,
                params.len()
            )));
        }
    };
    let usable = |f: f64| f > 0.0 && f.is_finite();
    if !(usable(pinhole[0]) && usable(pinhole[1]))
        || camera.params.iter().any(|p| !p.is_finite())
        || camera.width == 0
        || camera.height == 0
    {
        return Err(Error::InvalidInput(format!(
            "camera {}: unusable size {}x{} or parameters {:?}",
            camera.id, camera.width, camera.height, camera.params
        )));
    }
    Ok(Optics { pinhole, lens })
}

fn load_view(
    photos: &Path,
    image: &colmap::Image,
    camera: &colmap::Camera,
    downscale: u32,
) -> Result<View> {
    let Optics { pinhole, lens } = optics(camera)?;
    let path = photos.join(&image.name);
    let photo = image::open(&path)
        .map_err(|e| Error::IoError(format!("{}: {e}", path.display())))?
        .into_rgb8();
    let (width, height) = photo.dimensions();
    if width < downscale || height < downscale {
        return Err(Error::InvalidInput(format!(
            "{}: {width}x{height} pixels cannot be shrunk {downscale} times",
            path.display()
        )));
    }
    let sx = f64::from(width) / f64::from(camera.width);
    let sy = f64::from(height) / f64::from(camera.height);
    let [fx, fy, cx, cy] = pinhole;
    let pinhole = [fx * sx, fy * sy, cx * sx, cy * sy];

    let pixels: Vec<[u8; 3]> = photo.pixels().map(|p| p.0).collect();
    let (pixels, valid) = match lens {
        Lens::Pinhole => (pixels, None),
        lens => {
            let (pixels, valid) = undistort(&pixels, [width, height], pinhole, &lens);
            (pixels, Some(valid))
        }
    };
    let (pixels, valid, [width, height]) = shrink(pixels, valid, [width, height], downscale);
    let valid = valid.filter(|v| v.contains(&false));

    let s = f64::from(downscale);
    let [fx, fy, cx, cy] = pinhole.map(|v| v / s);
    // COLMAP counts from the corner of the first pixel, the rasterizer from its
    // centre.
    let intrinsics = CameraIntrinsicsF32::new(
        fx as f32,
        fy as f32,
        (cx - 0.5) as f32,
        (cy - 0.5) as f32,
        width,
        height,
    );
    Ok(View {
        name: image.name.clone(),
        camera: Camera::from(intrinsics).with_pose(&image.pose),
        pixels,
        valid,
    })
}

/// The photograph as a pinhole camera with the same focal lengths would have
/// taken it, and which of its pixels the photograph covers.
fn undistort(
    photo: &[[u8; 3]],
    [width, height]: [u32; 2],
    [fx, fy, cx, cy]: [f64; 4],
    lens: &Lens,
) -> (Vec<[u8; 3]>, Vec<bool>) {
    let (w, h) = (width as usize, height as usize);
    let corner = |u: f64, v: f64| ((u - cx) / fx).hypot((v - cy) / fy);
    let (right, bottom) = (f64::from(width), f64::from(height));
    let farthest = [(0.0, 0.0), (right, 0.0), (0.0, bottom), (right, bottom)]
        .map(|(u, v)| corner(u, v))
        .into_iter()
        .fold(0.0, f64::max);
    let limit = lens.turning_radius(farthest);
    (0..w * h)
        .into_par_iter()
        .map(|i| {
            let (u, v) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            let (x, y) = ((u - cx) / fx, (v - cy) / fy);
            if x.hypot(y) > limit {
                return ([0; 3], false);
            }
            let (x, y) = lens.distort(x, y);
            sample(photo, [w, h], fx * x + cx - 0.5, fy * y + cy - 0.5)
                .map_or(([0; 3], false), |color| (color, true))
        })
        .unzip()
}

/// Bilinear interpolation; `None` outside of the pixel centres.
fn sample(photo: &[[u8; 3]], [w, h]: [usize; 2], u: f64, v: f64) -> Option<[u8; 3]> {
    // The slack keeps the border of a lens without distortion.
    let inside = |c: f64, n: usize| c >= -1e-6 && c <= (n - 1) as f64 + 1e-6;
    if !(inside(u, w) && inside(v, h)) {
        return None;
    }
    let (u, v) = (u.max(0.0), v.max(0.0));
    let (x0, y0) = (u as usize, v as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (a, b) = (u - x0 as f64, v - y0 as f64);
    Some(std::array::from_fn(|c| {
        let at = |x: usize, y: usize| f64::from(photo[y * w + x][c]);
        let top = at(x0, y0) * (1.0 - a) + at(x1, y0) * a;
        let bottom = at(x0, y1) * (1.0 - a) + at(x1, y1) * a;
        (top * (1.0 - b) + bottom * b).round() as u8
    }))
}

/// Averages blocks of `factor` x `factor` pixels. A block with an invalid pixel
/// is invalid, and an incomplete block at the right or lower edge is left out.
fn shrink(
    pixels: Vec<[u8; 3]>,
    valid: Option<Vec<bool>>,
    size: [u32; 2],
    factor: u32,
) -> (Vec<[u8; 3]>, Option<Vec<bool>>, [u32; 2]) {
    if factor == 1 {
        return (pixels, valid, size);
    }
    let (n, width) = (factor as usize, size[0] as usize);
    let small = size.map(|s| s / factor);
    let block = |i: usize| {
        let (x, y) = (i % small[0] as usize * n, i / small[0] as usize * n);
        (y..y + n).flat_map(move |y| (x..x + n).map(move |x| y * width + x))
    };
    let blocks = small[0] as usize * small[1] as usize;
    let count = (n * n) as u64;
    let averaged = (0..blocks)
        .into_par_iter()
        .map(|i| {
            std::array::from_fn(|c| {
                let sum: u64 = block(i).map(|p| u64::from(pixels[p][c])).sum();
                ((sum + count / 2) / count) as u8
            })
        })
        .collect();
    let valid = valid.map(|valid| (0..blocks).map(|i| block(i).all(|p| valid[p])).collect());
    (averaged, valid, small)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shrinking_averages_whole_blocks() {
        // 5 x 4 pixels with the value 10 x + y; the last column is dropped.
        let pixels = (0..20).map(|i| [(i % 5 * 10 + i / 5) as u8; 3]).collect();
        let mut valid = vec![true; 20];
        valid[7] = false; // (2, 1)
        let (small, valid, size) = shrink(pixels, Some(valid), [5, 4], 2);
        assert_eq!(size, [2, 2]);
        // Means 5.5, 25.5, 7.5 and 27.5, rounded up.
        assert_eq!(
            small.iter().map(|p| p[0]).collect::<Vec<_>>(),
            [6, 26, 8, 28]
        );
        assert_eq!(valid.unwrap(), [true, false, true, true]);
    }

    #[test]
    fn undistortion_moves_a_point_back_to_its_pinhole_position() {
        // The photograph is a ramp, 2 * column, so the value read at a pixel is
        // the column of the photograph it came from.
        let [w, h] = [101u32, 81u32];
        let photo: Vec<[u8; 3]> = (0..w * h).map(|i| [(i % w * 2) as u8; 3]).collect();
        let k = [80.0, 80.0, 50.5, 40.5];
        let mut c = [0.0; 14];
        c[0] = -0.2;
        let lens = Lens::Perspective(ExtendedDistortion::from_coefficients(c));
        let (pixels, valid) = undistort(&photo, [w, h], k, &lens);
        // Row 40 is the optical axis: x = 0.5 goes to 0.5 (1 - 0.2 * 0.25) = 0.475.
        let at = |x: usize| pixels[40 * w as usize + x][0];
        assert_eq!((at(50), at(90)), (100, 176));
        assert!(
            valid.iter().all(|&v| v),
            "a barrel lens sees more than the pinhole"
        );

        c[0] = 0.2;
        let lens = Lens::Perspective(ExtendedDistortion::from_coefficients(c));
        let (_, valid) = undistort(&photo, [w, h], k, &lens);
        assert!(!valid[0] && valid[40 * w as usize + 50]);
    }

    #[test]
    fn a_folded_lens_model_is_not_followed_beyond_its_turning_point() {
        // r (1 - 0.3 r^2) grows up to r = 1 / sqrt(0.9) = 1.054 and then falls
        // back to 0: beyond that radius the model reads the middle of the
        // photograph a second time. A fisheye lens turns at that angle, which
        // the pinhole has at tan(1.054) = 1.765.
        let [w, h] = [201u32, 41u32];
        let photo = vec![[200u8; 3]; (w * h) as usize];
        let check = |lens: Lens, focal: f64, radius: f64| {
            let limit = focal * radius;
            assert!(limit > 60.0 && limit < 99.0);
            let (_, valid) = undistort(&photo, [w, h], [focal, focal, 100.5, 20.5], &lens);
            for x in 0..w as usize {
                let covered = (x as f64 - 100.0).abs() < limit;
                assert_eq!(valid[20 * w as usize + x], covered, "column {x}");
            }
        };
        let turn = 1.0 / 0.9f64.sqrt();
        let mut c = [0.0; 14];
        c[0] = -0.3;
        let lens = Lens::Perspective(ExtendedDistortion::from_coefficients(c));
        check(lens, 60.0, turn);
        let lens = Lens::Fisheye(FisheyeDistortion::new(-0.3, 0.0, 0.0, 0.0));
        check(lens, 50.0, turn.tan());
    }

    #[test]
    fn a_panorama_is_as_large_as_the_room_around_it() {
        // Two photographs from the middle of a room with walls 3 away, whose
        // points have their mean at the cameras.
        let camera = Camera::from(CameraIntrinsicsF32::new(4.0, 4.0, 1.0, 1.0, 2, 2));
        let view = View::new("view", camera, vec![[0; 3]; 4]).unwrap();
        let walls = [Vector3::x(), Vector3::y(), Vector3::z()].map(|w| 3.0f32 * w);
        let points = walls.map(|w| [Point3::from(w), Point3::from(-w)]);
        let scene = SplatScene {
            train: vec![view.clone(), view],
            test: Vec::new(),
            points: PointCloud::new(points.concat()),
        };
        assert!((scene.extent() - 3.0).abs() < 1e-6);
    }

    #[test]
    fn cameras_without_pixels_are_errors() {
        let camera = |width| colmap::Camera {
            id: 1,
            model: "PINHOLE".into(),
            width,
            height: 10,
            params: vec![10.0, 10.0, 5.0, 5.0],
            intrinsics: None,
        };
        assert!(optics(&camera(10)).is_ok());
        assert!(optics(&camera(0)).is_err());
    }

    #[test]
    fn a_view_without_a_valid_pixel_is_an_error() {
        let intrinsics = CameraIntrinsicsF32::new(4.0, 4.0, 1.0, 1.0, 2, 2);
        let mut view = View::new("view", intrinsics.into(), vec![[0; 3]; 4]).unwrap();
        view.valid = Some(vec![false, true, false, false]);
        assert!(view.check().is_ok());
        view.valid = Some(vec![false; 4]);
        assert!(view.check().is_err());
    }
}
