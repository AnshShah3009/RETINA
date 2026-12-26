//! Panoramas and mosaics from overlapping images.
//!
//! [`Stitcher`] does what `cv::Stitcher` does, in the same steps:
//!
//! 1. SIFT features are matched between all pairs of images. Pairs with enough
//!    matches that agree on one motion overlap; the largest group of connected
//!    images is the panorama, the others are left out.
//! 2. A bundle adjustment finds the direction and focal length of each camera,
//!    or the position of each scan, such that all matches fit at once. A pair
//!    that contradicts the others is dropped.
//! 3. The images are painted on a plane, cylinder or sphere, their exposure is
//!    evened out, and seams are placed where neighbours differ least.
//! 4. A multi-band blend hides the seams.
//!
//! The method is that of Brown and Lowe, "Automatic panoramic image stitching
//! using invariant features" (2007), with the graph cut seams of Kwatra et al.,
//! "Graphcut textures" (2003).

mod blend;
mod bundle;
mod cameras;
mod exposure;
mod matching;
mod projection;
mod seams;

use cv_core::Error;
use image::{GrayImage, RgbImage};
use nalgebra::{Matrix3, Point2, Vector3};
use rayon::prelude::*;

use crate::Result;
use blend::Blend;
use bundle::FreeFocal;
use cameras::Camera;
use matching::Link;
use projection::{Placement, Rect, Surface, Warped};
use seams::NOBODY;

/// How the images of one panorama differ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StitchMotion {
    /// The camera turned about its centre: a panorama, `cv::Stitcher::PANORAMA`.
    #[default]
    Rotation,
    /// Pictures of a flat thing taken straight from above, moved, turned and
    /// scaled: scans, `cv::Stitcher::SCANS`.
    Similarity,
}

/// The surface that a panorama of a turning camera is painted on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Projection {
    /// Straight lines stay straight. Only for narrow views: at 180 degrees the
    /// plane would be infinite.
    Plane,
    /// Verticals stay straight. For wide panoramas of one row.
    Cylindrical,
    /// Longitude and latitude. Has room for all directions.
    #[default]
    Spherical,
}

/// What is known about the focal lengths of a panorama.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum FocalLength {
    /// The length in pixels, the same for all images: it is not estimated.
    Known(f64),
    /// One unknown length for all images. Images of one camera without zoom
    /// tell it more surely together.
    Shared,
    /// Each image has its own, as in OpenCV.
    #[default]
    PerImage,
}

/// How differences in brightness between the images are evened out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExposureCompensation {
    /// Not at all.
    None,
    /// One gain for each image.
    Gain,
    /// One gain for each colour channel of each image, for a white balance that
    /// changes.
    Channels,
    /// Gains that vary within an image, which also evens out vignetting.
    #[default]
    Blocks,
    /// The last two together.
    ChannelBlocks,
}

/// Where one image ends and the next one starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SeamFinder {
    /// Each pixel comes from the image that shows it farthest from its border.
    Voronoi,
    /// Seams go where the images look the same, and so around things that
    /// moved.
    #[default]
    GraphCut,
}

/// How the images are joined at the seams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Blender {
    /// They are cut.
    Hard,
    /// They fade into each other, over about `radius` pixels on both sides.
    Feather {
        /// Half the width of the transition.
        radius: u32,
    },
    /// Coarse structure fades slowly and fine detail fast, so that neither
    /// steps nor double contours show.
    MultiBand {
        /// The coarsest structure is `2^bands` pixels large.
        bands: u32,
    },
}

impl Default for Blender {
    fn default() -> Self {
        Self::MultiBand { bands: 5 }
    }
}

/// Stitches overlapping images together, like `cv::Stitcher`.
///
/// ```
/// use cv_photo::{Blender, Stitcher};
/// use image::{Rgb, RgbImage};
///
/// // Two parts of one picture, 100 pixels apart.
/// let scene = |x: u32, y: u32| {
///     let (x, y) = (x / 11, y / 9);
///     let cell = (73 * x * x + 179 * y * y + 37 * x * y) % 251;
///     Rgb([cell as u8, (cell * 3 % 256) as u8, (cell * 7 % 256) as u8])
/// };
/// let left = RgbImage::from_fn(240, 180, |x, y| scene(x, y));
/// let right = RgbImage::from_fn(240, 180, |x, y| scene(x + 100, y));
///
/// let stitcher = Stitcher {
///     blender: Blender::Hard,
///     ..Stitcher::scans()
/// };
/// let mosaic = stitcher.stitch(&[left, right])?;
/// assert_eq!(mosaic.image.dimensions(), (340, 180));
/// // The first pixel of the second image is at (100, 0).
/// let [x, y] = mosaic.locate(1, [0.0, 0.0]).unwrap();
/// assert!((x - 100.0).abs() < 0.1 && y.abs() < 0.1);
/// # Ok::<(), cv_photo::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Stitcher {
    /// What moved between the images.
    pub motion: StitchMotion,
    /// The shape of the panorama. A similarity has no use for it.
    pub projection: Projection,
    /// What is known about the focal lengths.
    pub focal: FocalLength,
    /// Turn the panorama such that the horizon is a straight line, where OpenCV
    /// speaks of wave correction. Assumes that the camera was held upright.
    pub level: bool,
    /// How brightness is evened out.
    pub exposure: ExposureCompensation,
    /// Where the seams go.
    pub seams: SeamFinder,
    /// How the seams are hidden.
    pub blender: Blender,
    /// Features are searched in images of at most this size, in millions of
    /// pixels.
    pub registration_megapixels: f64,
    /// Exposure and seams are computed on images of at most this size.
    pub seam_megapixels: f64,
    /// Images are reduced to this size before they are put together. `None`
    /// keeps all their detail.
    pub output_megapixels: Option<f64>,
    /// Upper limit on the features of one image.
    pub features: usize,
    /// How sure two images must be to overlap, as in `cv::Stitcher`: matches
    /// that agree divided by those that chance would give.
    pub confidence: f64,
    /// Match each image only with this many that follow it. For long series in
    /// the order they were taken; `None` tries all pairs.
    pub match_window: Option<usize>,
}

impl Default for Stitcher {
    fn default() -> Self {
        Self {
            motion: StitchMotion::Rotation,
            projection: Projection::default(),
            focal: FocalLength::default(),
            level: true,
            exposure: ExposureCompensation::default(),
            seams: SeamFinder::default(),
            blender: Blender::default(),
            registration_megapixels: 0.6,
            seam_megapixels: 0.1,
            output_megapixels: None,
            features: 1500,
            confidence: 1.0,
            match_window: None,
        }
    }
}

/// Where one image belongs in a panorama.
#[derive(Debug, Clone, PartialEq)]
pub struct StitchCamera {
    /// Index of the image in the list given to the [`Stitcher`].
    pub image: usize,
    /// Width and height of the image.
    pub size: (u32, u32),
    /// The pinhole matrix, with the principal point in the middle of the image.
    /// The identity for a [`StitchMotion::Similarity`].
    pub intrinsics: Matrix3<f64>,
    /// Turns directions in the camera into directions in the panorama: x to the
    /// right, y down, z straight ahead. For a [`StitchMotion::Similarity`] the
    /// map from pixels of the image to the mosaic.
    pub rotation: Matrix3<f64>,
}

/// The cameras of the images that belong together.
#[derive(Debug, Clone, PartialEq)]
pub struct StitchAlignment {
    /// What moved between the images.
    pub motion: StitchMotion,
    /// The cameras in the order of their images.
    pub cameras: Vec<StitchCamera>,
    /// Root of the mean squared distance between the places of matching
    /// features, in pixels of the images. Outliers do not count.
    pub rms_error: f64,
}

/// A finished panorama.
#[derive(Debug, Clone)]
pub struct Panorama {
    /// The picture, black where no image is.
    pub image: RgbImage,
    /// 255 where an image is, 0 elsewhere.
    pub mask: GrayImage,
    /// The cameras it was made with.
    pub alignment: StitchAlignment,
    surface: Surface,
    origin: [i64; 2],
}

impl Panorama {
    /// The place in the panorama that shows a pixel of one of the input images,
    /// or `None` for an image that is not part of it.
    pub fn locate(&self, image: usize, [x, y]: [f64; 2]) -> Option<[f64; 2]> {
        let mut cameras = self.alignment.cameras.iter();
        let camera = cameras.find(|camera| camera.image == image)?;
        let ray = camera.to_world()? * Vector3::new(x, y, 1.0);
        let [u, v] = self.surface.project(&ray)?;
        Some([u - self.origin[0] as f64, v - self.origin[1] as f64])
    }

    /// The largest rectangle without a black pixel, as x, y, width and height.
    ///
    /// ```
    /// # use cv_photo::Stitcher;
    /// # use image::{Rgb, RgbImage};
    /// # let cell = |x: u32, y: u32| (73 * x * x + 179 * y * y + 37 * x * y) % 251;
    /// # let scene = |x: u32, y: u32| Rgb([cell(x / 11, y / 9) as u8; 3]);
    /// # let left = RgbImage::from_fn(240, 180, |x, y| scene(x, y));
    /// # let lower = RgbImage::from_fn(240, 180, |x, y| scene(x + 90, y + 30));
    /// // The second image is 90 pixels to the right and 30 pixels lower.
    /// let mosaic = Stitcher::scans().stitch(&[left, lower])?;
    /// let (x, y, width, height) = mosaic.largest_rectangle();
    /// assert!(x <= 1 && y.abs_diff(30) <= 1);
    /// assert!(width.abs_diff(330) <= 2 && height.abs_diff(150) <= 2);
    /// # Ok::<(), cv_photo::Error>(())
    /// ```
    pub fn largest_rectangle(&self) -> (u32, u32, u32, u32) {
        let w = self.mask.width() as usize;
        let mut best = (0, 0, 0, 0);
        // Covered pixels above each column, and the columns that still limit
        // the rectangles that end in the current row.
        let mut above = vec![0u32; w + 1];
        let mut open: Vec<usize> = Vec::new();
        for (y, row) in self.mask.as_raw().chunks_exact(w.max(1)).enumerate() {
            for (above, covered) in above.iter_mut().zip(row) {
                *above = if *covered > 0 { *above + 1 } else { 0 };
            }
            open.clear();
            for x in 0..=w {
                while let Some(&last) = open.last() {
                    if above[last] <= above[x] {
                        break;
                    }
                    open.pop();
                    let left = open.last().map_or(0, |&before| before + 1);
                    let (width, height) = ((x - left) as u32, above[last]);
                    if u64::from(width) * u64::from(height) > u64::from(best.2) * u64::from(best.3)
                    {
                        best = (left as u32, y as u32 + 1 - height, width, height);
                    }
                }
                open.push(x);
            }
        }
        best
    }

    /// The picture cut to [`Panorama::largest_rectangle`].
    pub fn cropped(&self) -> RgbImage {
        let (x, y, w, h) = self.largest_rectangle();
        image::imageops::crop_imm(&self.image, x, y, w, h).to_image()
    }
}

impl StitchCamera {
    fn to_world(&self) -> Option<Matrix3<f64>> {
        Some(self.rotation * self.intrinsics.try_inverse()?)
    }
}

/// The scale that reduces the largest image to `megapixels`, at most 1.
fn scale_to(images: &[&RgbImage], megapixels: f64) -> f64 {
    let pixels = |i: &&RgbImage| f64::from(i.width()) * f64::from(i.height());
    let largest = images.iter().map(pixels).fold(1.0, f64::max);
    (megapixels * 1e6 / largest).sqrt().min(1.0)
}

impl Stitcher {
    /// Settings for a camera that turns. The same as `Stitcher::default()`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Settings for scans and other pictures of flat things.
    pub fn scans() -> Self {
        Self {
            motion: StitchMotion::Similarity,
            exposure: ExposureCompensation::None,
            ..Self::default()
        }
    }

    /// Aligns the images and puts them together. Images that do not belong to
    /// the largest group that overlaps are left out;
    /// [`Panorama::alignment`] says which are in.
    ///
    /// # Errors
    /// - [`Error::InvalidInput`] for less than two images, an empty image or
    ///   settings out of range.
    /// - [`Error::AlgorithmError`] if no two images overlap, or if the images
    ///   show too much for the chosen [`Projection`].
    pub fn stitch(&self, images: &[RgbImage]) -> Result<Panorama> {
        self.compose(images, &self.align(images)?)
    }

    /// Finds the cameras of the largest group of images that overlap.
    ///
    /// # Errors
    /// As [`Stitcher::stitch`].
    pub fn align(&self, images: &[RgbImage]) -> Result<StitchAlignment> {
        let mut groups = self.align_all(images)?;
        if groups.is_empty() {
            return Err(Error::AlgorithmError(
                "no two of the images overlap enough to be stitched".into(),
            ));
        }
        Ok(groups.swap_remove(0))
    }

    /// Sorts the images into panoramas: groups of two or more that overlap,
    /// those with the most images first.
    ///
    /// # Errors
    /// [`Error::InvalidInput`] as for [`Stitcher::stitch`]. Images that do not
    /// overlap are no error; they are in none of the groups.
    pub fn align_all(&self, images: &[RgbImage]) -> Result<Vec<StitchAlignment>> {
        self.check(images)?;
        let scale = scale_to(
            &images.iter().collect::<Vec<_>>(),
            self.registration_megapixels,
        );
        let features = images
            .par_iter()
            .map(|image| matching::find_features(image, scale, self.features))
            .collect::<Result<Vec<_>>>()?;
        let links = matching::link(&features, self.motion, self.match_window, self.confidence);

        let all: Vec<usize> = (0..images.len()).collect();
        let mut waiting: Vec<(Vec<usize>, Vec<Link>)> = split(&all, links);
        let mut done = Vec::new();
        while let Some((group, mut links)) = waiting.pop() {
            let (root, mut cameras) = self.solve(images, &group, &links, scale);
            // A pair of pictures of similar but different things contradicts
            // the others. Without the worst one the rest may agree.
            let error = |link: &Link| bundle::median_error(link, &cameras, self.motion);
            let worst = (0..links.len())
                .map(|i| (error(&links[i]), i))
                .max_by(|a, b| a.0.total_cmp(&b.0));
            match worst {
                Some((error, i)) if error > CONTRADICTION => {
                    links.remove(i);
                    waiting.extend(split(&group, links));
                }
                _ => {
                    for _ in 0..2 {
                        links = self.refine(&features, &group, root, &links, &mut cameras);
                    }
                    done.push(self.finish(images, &group, &links, &cameras, scale));
                }
            }
        }
        done.sort_by_key(|a| (std::cmp::Reverse(a.cameras.len()), a.cameras[0].image));
        Ok(done)
    }

    fn check(&self, images: &[RgbImage]) -> Result<()> {
        let invalid = |message: String| Err(Error::InvalidInput(message));
        if images.len() < 2 {
            return invalid(format!(
                "at least 2 images are needed, got {}",
                images.len()
            ));
        }
        if let Some(i) = images
            .iter()
            .position(|i| i.width() == 0 || i.height() == 0)
        {
            return invalid(format!("image {i} is empty"));
        }
        let mut positive = vec![
            ("registration_megapixels", self.registration_megapixels),
            ("seam_megapixels", self.seam_megapixels),
        ];
        positive.extend(self.output_megapixels.map(|v| ("output_megapixels", v)));
        if let Some((name, value)) = positive.iter().find(|(_, v)| *v < 1e-6) {
            return invalid(format!("{name} must be at least one pixel, got {value}"));
        }
        positive.push(("confidence", self.confidence));
        if let FocalLength::Known(focal) = self.focal {
            positive.push(("the focal length", focal));
        }
        if self.features == 0 || self.match_window == Some(0) {
            return invalid("features and match_window must be positive".into());
        }
        match positive.iter().find(|(_, v)| !(*v > 0.0 && v.is_finite())) {
            Some((name, value)) => invalid(format!("{name} must be positive, got {value}")),
            None => Ok(()),
        }
    }

    /// The cameras of a connected group, in pixels of the images times `scale`,
    /// and which of them defines the frame of the others.
    fn solve(
        &self,
        images: &[RgbImage],
        group: &[usize],
        links: &[Link],
        scale: f64,
    ) -> (usize, Vec<Camera>) {
        let middle = |n: u32| (f64::from(n) - 1.0) / 2.0 * scale;
        let mut cameras: Vec<Camera> = images
            .iter()
            .map(|image| Camera {
                focal: 1.0,
                center: Point2::new(middle(image.width()), middle(image.height())),
                matrix: Matrix3::identity(),
            })
            .collect();
        let free = self.free_focal();
        if let FocalLength::Known(focal) = self.focal
            && self.motion == StitchMotion::Rotation
        {
            cameras.iter_mut().for_each(|c| c.focal = focal * scale);
        }
        if free != FreeFocal::No {
            let sides = group
                .iter()
                .map(|&i| images[i].width().max(images[i].height()));
            let size = f64::from(sides.max().unwrap_or(1)) * scale;
            let focal = cameras::guess_focal(links, &cameras, size);
            cameras.iter_mut().for_each(|c| c.focal = focal);
        }
        let root = cameras::chain(group, links, self.motion, &mut cameras);
        let mut adjust = |links: &[Link], free: FreeFocal| {
            bundle::adjust(group, root, links, &mut cameras, self.motion, free);
            bundle::without_outliers(links, &cameras, self.motion, 2.0 * matching::THRESHOLD)
        };
        // One length for all is surer as long as nothing fits.
        let first = if free == FreeFocal::Each {
            FreeFocal::One
        } else {
            free
        };
        let mut good = adjust(links, first);
        if free == FreeFocal::Each {
            good = adjust(links, free);
        }
        adjust(&good, free);
        (root, cameras)
    }

    fn free_focal(&self) -> FreeFocal {
        match (self.motion, self.focal) {
            (StitchMotion::Similarity, _) | (_, FocalLength::Known(_)) => FreeFocal::No,
            (_, FocalLength::Shared) => FreeFocal::One,
            (_, FocalLength::PerImage) => FreeFocal::Each,
        }
    }

    /// Matches again where the cameras say that the features are, which finds
    /// many more than the first search, and fits the cameras to these matches.
    fn refine(
        &self,
        features: &[matching::Features],
        group: &[usize],
        root: usize,
        links: &[Link],
        cameras: &mut [Camera],
    ) -> Vec<Link> {
        let window = self.match_window.unwrap_or(usize::MAX);
        let pairs: Vec<(usize, usize)> = group
            .iter()
            .flat_map(|&i| group.iter().map(move |&j| (i, j)))
            .filter(|&(i, j)| i < j && j - i <= window)
            .collect();
        let known = |pair| links.iter().find(|l| (l.from, l.to) == pair);
        let links: Vec<Link> = pairs
            .par_iter()
            .filter_map(|&pair| {
                matching::link_again(
                    features,
                    pair,
                    cameras,
                    self.motion,
                    known(pair),
                    self.confidence,
                )
            })
            .collect();
        let free = self.free_focal();
        bundle::adjust(group, root, &links, cameras, self.motion, free);
        // Rounding must not make outliers of exact matches.
        let clean = bundle::without_outliers(&links, cameras, self.motion, 1.0);
        bundle::adjust(group, root, &clean, cameras, self.motion, free);
        links
    }

    /// Cameras in full pixels, with a level horizon.
    fn finish(
        &self,
        images: &[RgbImage],
        group: &[usize],
        links: &[Link],
        cameras: &[Camera],
        scale: f64,
    ) -> StitchAlignment {
        let turn = if self.level && self.motion == StitchMotion::Rotation {
            let rotations: Vec<_> = group.iter().map(|&i| cameras[i].matrix).collect();
            cameras::leveling(&rotations)
        } else {
            Matrix3::identity()
        };
        let shrink = Matrix3::new_scaling(scale);
        let enlarge = Matrix3::new_scaling(1.0 / scale);
        let cameras_out = group.iter().map(|&i| {
            let camera = &cameras[i];
            let (intrinsics, rotation) = match self.motion {
                StitchMotion::Rotation => (enlarge * camera.intrinsics(), turn * camera.matrix),
                StitchMotion::Similarity => (Matrix3::identity(), enlarge * camera.matrix * shrink),
            };
            StitchCamera {
                image: i,
                size: images[i].dimensions(),
                intrinsics,
                rotation,
            }
        });
        StitchAlignment {
            motion: self.motion,
            cameras: cameras_out.collect(),
            rms_error: bundle::rms_error(links, cameras, self.motion) / scale,
        }
    }

    /// Puts images together whose cameras are known, from [`Stitcher::align`]
    /// or elsewhere. The images can be other versions of those that were
    /// aligned, as long as they have the same sizes.
    ///
    /// # Errors
    /// - [`Error::InvalidInput`] if the cameras do not belong to the images or
    ///   have no inverse.
    /// - [`Error::AlgorithmError`] if the images show too much for the chosen
    ///   [`Projection`].
    pub fn compose(&self, images: &[RgbImage], alignment: &StitchAlignment) -> Result<Panorama> {
        self.check(images)?;
        let cameras = &alignment.cameras;
        if cameras.is_empty() || cameras.len() >= usize::from(NOBODY) {
            return Err(Error::InvalidInput(format!(
                "the alignment has {} cameras",
                cameras.len()
            )));
        }
        let mut used = Vec::new();
        let mut placements = Vec::new();
        for camera in cameras {
            let image = images
                .get(camera.image)
                .filter(|i| i.dimensions() == camera.size);
            let placement = camera
                .to_world()
                .and_then(|m| Placement::new(m, camera.size));
            let (Some(image), Some(placement)) = (image, placement) else {
                return Err(Error::InvalidInput(format!(
                    "the camera of image {} does not fit the images",
                    camera.image
                )));
            };
            used.push(image);
            placements.push(placement);
        }

        let output = self.output_megapixels.map_or(1.0, |m| scale_to(&used, m));
        let mut surface = match alignment.motion {
            StitchMotion::Rotation => {
                let mut focal: Vec<f64> = cameras.iter().map(|c| c.intrinsics[(0, 0)]).collect();
                focal.sort_by(f64::total_cmp);
                Surface {
                    projection: self.projection,
                    scale: focal[focal.len() / 2],
                }
            }
            StitchMotion::Similarity => Surface {
                projection: Projection::Plane,
                scale: 1.0,
            },
        };
        let (labels, gains) = self.plan(&used, &placements, surface)?;

        surface.scale *= output;
        let reduced: Vec<RgbImage>;
        if output < 1.0 {
            reduced = used
                .par_iter()
                .map(|i| matching::shrink(i, output))
                .collect();
            used = reduced.iter().collect();
            for (placement, image) in placements.iter_mut().zip(&reduced) {
                *placement = placement.resized(image.dimensions());
            }
        }
        let (rect, bounds) = canvas(&placements, &surface)?;
        let owners = enlarge_labels(&labels, output, rect, &bounds, &placements, &surface);

        let (bands, radius) = match self.blender {
            Blender::Hard => (0, 0),
            // Wider than the panorama is the same everywhere in it.
            Blender::Feather { radius } => (
                0,
                i64::from(radius.div_ceil(2)).min(rect.w.max(rect.h) as i64),
            ),
            Blender::MultiBand { bands } => (bands.min(16), 0),
        };
        let mut blend = Blend::new(rect, bands);
        for (index, own) in owned(&owners, rect, used.len()).into_iter().enumerate() {
            if own.is_empty() {
                continue;
            }
            let wider = Rect {
                x: own.x - 2 * radius,
                y: own.y - 2 * radius,
                w: own.w + 4 * radius as usize,
                h: own.h + 4 * radius as usize,
            };
            let needed = blend.needed(&wider);
            let Warped {
                mut rgb, inside, ..
            } = placements[index].warp(used[index], &surface, &needed);
            gains[index].apply(&surface, &needed, &mut rgb);
            let mut weights = vec![0.0f32; needed.w * needed.h];
            let shared = needed.intersection(&rect);
            for y in shared.y..shared.bottom() {
                let to = (y - needed.y) as usize * needed.w + (shared.x - needed.x) as usize;
                let from = (y - rect.y) as usize * rect.w + (shared.x - rect.x) as usize;
                let owners = &owners[from..][..shared.w];
                for (weight, &owner) in weights[to..].iter_mut().zip(owners) {
                    *weight = f32::from(u8::from(usize::from(owner) == index));
                }
            }
            if radius > 0 {
                let own = weights.clone();
                blend::soften(&mut weights, needed.w, needed.h, radius as usize);
                for ((weight, own), inside) in weights.iter_mut().zip(own).zip(&inside) {
                    // Little may be left of a narrow part, but its owner can be
                    // the only one that shows it.
                    *weight = if *inside > 0.0 {
                        weight.max(1e-3 * own)
                    } else {
                        0.0
                    };
                }
            }
            blend.add(&needed, rgb, weights);
        }
        let mask = owners.iter().map(|&o| if o == NOBODY { 0 } else { 255 });
        let mask = GrayImage::from_raw(rect.w as u32, rect.h as u32, mask.collect());
        Ok(Panorama {
            image: blend.finish(|i| owners[i] != NOBODY),
            mask: mask.unwrap_or_default(),
            alignment: alignment.clone(),
            surface,
            origin: [rect.x, rect.y],
        })
    }

    /// Finds gains and seams on small images.
    fn plan(
        &self,
        images: &[&RgbImage],
        placements: &[Placement],
        surface: Surface,
    ) -> Result<(seams::Labels, Vec<exposure::Gains>)> {
        let scale = scale_to(images, self.seam_megapixels);
        let surface = Surface {
            scale: surface.scale * scale,
            ..surface
        };
        let small: Vec<RgbImage> = images
            .par_iter()
            .map(|image| matching::shrink(image, scale))
            .collect();
        let placements: Vec<Placement> = placements
            .iter()
            .zip(&small)
            .map(|(placement, image)| placement.resized(image.dimensions()))
            .collect();
        let (_, bounds) = canvas(&placements, &surface)?;
        let mut warped: Vec<Warped> = placements
            .par_iter()
            .zip(&small)
            .zip(&bounds)
            .map(|((placement, image), rect)| placement.warp(image, &surface, rect))
            .collect();
        let gains = exposure::find_gains(&warped, surface.scale, self.exposure);
        for (image, gains) in warped.iter_mut().zip(&gains) {
            gains.apply(&surface, &image.rect, &mut image.rgb);
        }
        let labels = seams::find_seams(&warped, scale, self.seams);
        Ok((labels, gains))
    }
}

/// Median error of the matches of a pair, in pixels of the small images, that
/// says that they do not show the same thing. Lenses that bend lines and a
/// camera that moved a little stay well below.
const CONTRADICTION: f64 = 5.0 * matching::THRESHOLD;

/// The connected groups of two images or more, with their links.
fn split(images: &[usize], links: Vec<Link>) -> Vec<(Vec<usize>, Vec<Link>)> {
    let groups = matching::components(images, &links);
    let mut groups: Vec<(Vec<usize>, Vec<Link>)> = groups
        .into_iter()
        .filter(|group| group.len() > 1)
        .map(|group| (group, Vec::new()))
        .collect();
    for link in links {
        if let Some((_, links)) = groups.iter_mut().find(|(g, _)| g.contains(&link.from)) {
            links.push(link);
        }
    }
    groups
}

/// The rectangle of the whole panorama and those of the images.
fn canvas(placements: &[Placement], surface: &Surface) -> Result<(Rect, Vec<Rect>)> {
    let too_wide = || {
        Error::AlgorithmError(format!(
            "the images show too much for a {:?} projection",
            surface.projection
        ))
    };
    let bounds = placements
        .iter()
        .map(|placement| placement.bounds(surface).ok_or_else(too_wide))
        .collect::<Result<Vec<Rect>>>()?;
    let rect = bounds.iter().copied().reduce(|a, b| a.union(&b));
    let rect = rect.filter(|r| !r.is_empty()).ok_or_else(too_wide)?;
    let pixels = |(w, h): (u32, u32)| u64::from(w) * u64::from(h);
    let given: u64 = placements.iter().map(|p| pixels(p.size)).sum();
    // Near its limit a plane gets as large as one likes.
    let limit = (30 * given).min(u64::from(u32::MAX) / 4);
    if rect.w as u64 * rect.h as u64 > limit {
        return Err(too_wide());
    }
    Ok((rect, bounds))
}

/// The labels in full size, with smooth borders, as indices into the images.
/// `output` is the size of the panorama relative to the images.
fn enlarge_labels(
    small: &seams::Labels,
    output: f64,
    rect: Rect,
    bounds: &[Rect],
    placements: &[Placement],
    surface: &Surface,
) -> Vec<u16> {
    let ratio = small.scale / output;
    let mut owners = vec![NOBODY; rect.w * rect.h];
    // How much of a pixel belongs to its owner so far.
    let mut shares = vec![0u8; rect.w * rect.h];
    let place = |at: i64, start: i64, length: usize| {
        let at = (at as f64 * ratio - start as f64).clamp(0.0, (length - 1) as f64);
        let low = at as usize;
        (low, (low + 1).min(length - 1), (at - low as f64) as f32)
    };
    for (index, (bounds, placement)) in bounds.iter().zip(placements).enumerate() {
        if bounds.is_empty() {
            continue;
        }
        let inside = placement.interior(surface, bounds);
        let columns: Vec<_> = (0..bounds.w)
            .map(|x| place(bounds.x + x as i64, small.rect.x, small.rect.w))
            .collect();
        let first = (bounds.y - rect.y) as usize;
        let shift = (bounds.x - rect.x) as usize;
        let rows = first * rect.w..(first + bounds.h) * rect.w;
        owners[rows.clone()]
            .par_chunks_mut(rect.w)
            .zip(shares[rows].par_chunks_mut(rect.w))
            .zip(inside.par_chunks(bounds.w))
            .enumerate()
            .for_each(|(y, ((owners, shares), inside))| {
                let (top, bottom, down) = place(bounds.y + y as i64, small.rect.y, small.rect.h);
                let is_mine = |row: usize, column: usize| {
                    let label = small.labels[row * small.rect.w + column];
                    f32::from(u8::from(usize::from(label) == index))
                };
                let owners = &mut owners[shift..];
                let shares = &mut shares[shift..];
                for (x, &(left, right, along)) in columns.iter().enumerate() {
                    if inside[x] == 0.0 {
                        continue;
                    }
                    let line = |row: usize| {
                        let (a, b) = (is_mine(row, left), is_mine(row, right));
                        a + (b - a) * along
                    };
                    let (above, below) = (line(top), line(bottom));
                    // Even a pixel that no seam gave away has an owner.
                    let share = 1 + (254.0 * (above + (below - above) * down)) as u8;
                    if share > shares[x] {
                        (owners[x], shares[x]) = (index as u16, share);
                    }
                }
            });
    }
    owners
}

/// The smallest rectangle around the pixels of each owner.
fn owned(owners: &[u16], rect: Rect, count: usize) -> Vec<Rect> {
    let nothing = Rect {
        x: 0,
        y: 0,
        w: 0,
        h: 0,
    };
    let mut found = vec![nothing; count];
    for (y, row) in owners.chunks_exact(rect.w).enumerate() {
        let mut start = 0;
        for run in row.chunk_by(|a, b| a == b) {
            let here = Rect {
                x: rect.x + start as i64,
                y: rect.y + y as i64,
                w: run.len(),
                h: 1,
            };
            start += run.len();
            if let Some(found) = found.get_mut(usize::from(run[0])) {
                *found = if found.is_empty() {
                    here
                } else {
                    found.union(&here)
                };
            }
        }
    }
    found
}
