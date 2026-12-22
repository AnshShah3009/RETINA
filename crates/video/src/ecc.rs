//! Alignment of two images by the enhanced correlation coefficient (ECC) of
//! Evangelidis and Psarakis, "Parametric Image Alignment using Enhanced
//! Correlation Coefficient Maximization", 2008, over an image pyramid.
//!
//! Follows OpenCV 5's `video/src/eccms.cpp` (Apache-2.0), with these
//! differences: the pyramid is not rounded to bytes, a pixel counts when its
//! mask says so (OpenCV's bilinear path tests the vertical gradient instead,
//! and so skips flat pixels), and rotations beyond a quarter turn are kept.

use crate::optical_flow::pyr_down;
use crate::{Error, Result};
use fearless_simd::{Level, Simd, dispatch, f32x4, f32x8, prelude::*};
use image::GrayImage;
use nalgebra::{Matrix3, SMatrix, SVector};
use rayon::prelude::*;

/// What [`find_transform_ecc`] may move.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum EccMotion {
    /// Two parameters: a shift.
    Translation,
    /// Three parameters: a rotation and a shift.
    Euclidean,
    /// Six parameters.
    #[default]
    Affine,
    /// Eight parameters.
    Homography,
}

/// Parameters of [`find_transform_ecc`]. The defaults are OpenCV's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EccParams {
    /// The kind of transform.
    pub motion: EccMotion,
    /// Levels of the pyramid, each half as large as the one before. More
    /// levels find larger motions; 1 uses the images as they are.
    pub levels: usize,
    /// Most iterations on every level.
    pub max_iterations: usize,
    /// A level is done when an iteration changes the correlation by less.
    pub epsilon: f64,
    /// Whether to smooth every level with a 5x5 binomial filter.
    pub smooth: bool,
}

impl Default for EccParams {
    fn default() -> Self {
        Self {
            motion: EccMotion::default(),
            levels: 4,
            max_iterations: 50,
            epsilon: 1e-6,
            smooth: true,
        }
    }
}

/// The result of [`find_transform_ecc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EccAlignment {
    /// Maps a pixel of the reference to that of the sample with the same
    /// content. Its last element is 1.
    pub transform: Matrix3<f64>,
    /// The correlation of the aligned images: 1 for the same content up to
    /// brightness and contrast, 0 for none in common.
    pub correlation: f64,
}

/// Find the transform between two images of one scene from their pixels, as
/// `cv2.findTransformECCMultiScale` does.
///
/// Brightness and contrast may differ, and so may the sizes of the images.
/// The method climbs from where it starts: for motions beyond a few pixels on
/// the smallest pyramid level pass a rough transform as `initial`, for example
/// from feature matches. For [`EccMotion::Translation`] only the shift of
/// `initial` changes, for [`EccMotion::Euclidean`] its rotation is kept, but
/// not a scale.
///
/// Masks have the size of their image; pixels where they are 0 do not count.
///
/// Warping the sample onto the reference takes the transform as it is where a
/// function asks for the map from the output to the input (OpenCV's
/// `WARP_INVERSE_MAP`).
///
/// # Errors
///
/// - [`Error::DimensionMismatch`] for a mask of another size.
/// - [`Error::InvalidInput`] for images too small for the levels, no levels,
///   or an `initial` that is not finite or of another kind than the motion.
/// - [`Error::AlgorithmError`] when the images do not overlap, have too little
///   texture, or the correlation cannot be increased.
///
/// # Example
///
/// ```
/// use cv_video::{EccMotion, EccParams, find_transform_ecc};
/// use image::{GrayImage, Luma};
///
/// let scene = |x: f64, y: f64| {
///     Luma([(128.0 + 50.0 * (x / 9.0).sin() + 50.0 * (y / 7.0 + x / 20.0).cos()) as u8])
/// };
/// let first = GrayImage::from_fn(128, 96, |x, y| scene(x as f64, y as f64));
/// // The camera moved: everything is 5.5 pixels further right.
/// let second = GrayImage::from_fn(128, 96, |x, y| scene(x as f64 - 5.5, y as f64));
///
/// let params = EccParams { motion: EccMotion::Translation, ..Default::default() };
/// let found = find_transform_ecc(&first, &second, None, None, None, &params)?;
/// assert!((found.transform[(0, 2)] - 5.5).abs() < 0.05);
/// assert!(found.transform[(1, 2)].abs() < 0.05);
/// assert!(found.correlation > 0.999);
/// # Ok::<(), cv_video::Error>(())
/// ```
pub fn find_transform_ecc(
    reference: &GrayImage,
    sample: &GrayImage,
    reference_mask: Option<&GrayImage>,
    sample_mask: Option<&GrayImage>,
    initial: Option<&Matrix3<f64>>,
    params: &EccParams,
) -> Result<EccAlignment> {
    for (image, mask) in [(reference, reference_mask), (sample, sample_mask)] {
        if mask.is_some_and(|mask| mask.dimensions() != image.dimensions()) {
            return Err(Error::DimensionMismatch(format!(
                "ECC mask for an image of {:?} has another size",
                image.dimensions()
            )));
        }
        let (width, height) = image.dimensions();
        let halvings = params.levels.saturating_sub(1).min(32) as u32;
        let smallest = u64::from(width.min(height)).div_ceil(1 << halvings);
        if params.levels == 0 || smallest < 2 {
            return Err(Error::InvalidInput(format!(
                "ECC with {} levels of an image of {width}x{height}",
                params.levels
            )));
        }
    }
    let mut map = initial_map(initial, params.motion)?;

    let reference = pyramid(reference, reference_mask, params);
    let sample = pyramid(sample, sample_mask, params);
    map = scaled(&map, 0.5f64.powi(params.levels as i32 - 1));
    let mut correlation = -1.0f64;
    for (level, (reference, sample)) in reference.iter().zip(&sample).enumerate().rev() {
        let texels = sample.texels();
        let mut last = -params.epsilon;
        for _ in 0..params.max_iterations {
            if (correlation - last).abs() < params.epsilon {
                break;
            }
            last = correlation;
            correlation = step(&mut map, reference, sample.width, &texels, params.motion)?;
        }
        if level > 0 {
            map = scaled(&map, 2.0);
        }
    }
    Ok(EccAlignment {
        transform: map,
        correlation,
    })
}

fn initial_map(initial: Option<&Matrix3<f64>>, motion: EccMotion) -> Result<Matrix3<f64>> {
    let Some(initial) = initial else {
        return Ok(Matrix3::identity());
    };
    let map = initial / initial[(2, 2)];
    if !map.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidInput(
            "the initial transform of ECC is not finite".into(),
        ));
    }
    if motion != EccMotion::Homography && (map[(2, 0)] != 0.0 || map[(2, 1)] != 0.0) {
        return Err(Error::InvalidInput(format!(
            "a projective initial transform for ECC with {motion:?}"
        )));
    }
    Ok(map)
}

/// The map between images `scale` times as large.
fn scaled(map: &Matrix3<f64>, scale: f64) -> Matrix3<f64> {
    let mut map = *map;
    for i in 0..2 {
        map[(i, 2)] *= scale;
        map[(2, i)] /= scale;
    }
    map
}

/// One pyramid level: samples in `0..=1` and a mask of zeros and ones.
struct EccLevel {
    width: usize,
    height: usize,
    image: Vec<f32>,
    mask: Vec<f32>,
}

fn pyramid(image: &GrayImage, mask: Option<&GrayImage>, params: &EccParams) -> Vec<EccLevel> {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let samples = image.as_raw().iter().map(|&v| f32::from(v) / 255.0);
    let masked = mask.is_some();
    let mask = match mask {
        Some(mask) => mask.as_raw().iter().map(|&v| f32::from(v != 0)).collect(),
        None => vec![1.0; width * height],
    };
    let mut levels = vec![EccLevel {
        width,
        height,
        image: samples.collect(),
        mask,
    }];
    while levels.len() < params.levels {
        let last = &levels[levels.len() - 1];
        let (image, width, height) = pyr_down(&last.image, last.width, last.height);
        let mask = if masked {
            let (mut mask, ..) = pyr_down(&last.mask, last.width, last.height);
            // Only what no masked pixel has gone into.
            for v in &mut mask {
                *v = f32::from(*v > 254.5 / 255.0);
            }
            mask
        } else {
            vec![1.0; width * height]
        };
        levels.push(EccLevel {
            width,
            height,
            image,
            mask,
        });
    }
    if params.smooth {
        for level in &mut levels {
            level.image = smoothed(&level.image, level.width);
        }
    }
    levels
}

/// The 5x5 binomial filter, mirrored at the borders (`GaussianBlur` with size
/// 5 and no sigma).
fn smoothed(image: &[f32], width: usize) -> Vec<f32> {
    const WEIGHTS: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
    let height = image.len() / width;
    // Row or column `i - 2 + k`, mirrored about the first and the last.
    let mirror = |i: usize, k: usize, n: usize| {
        let i = (i + k).abs_diff(2);
        if i < n {
            i
        } else {
            (2 * (n - 1)).saturating_sub(i)
        }
    };
    let row = |y: usize| &image[y * width..][..width];
    let mut out = vec![0.0; image.len()];
    out.par_chunks_mut(width).enumerate().for_each_init(
        || vec![0.0; width],
        |down, (y, out)| {
            let rows: [&[f32]; 5] = std::array::from_fn(|k| row(mirror(y, k, height)));
            let [a, b, c, d, e] = rows;
            let outer = a.iter().zip(e);
            for (((v, (a, e)), (b, d)), c) in down.iter_mut().zip(outer).zip(b.iter().zip(d)).zip(c)
            {
                *v = (a + e) * WEIGHTS[0] + (b + d) * WEIGHTS[1] + c * WEIGHTS[2];
            }
            let inner = 2..width.saturating_sub(2).max(2);
            for (window, out) in down.windows(5).zip(&mut out[2.min(width)..]) {
                *out = (window[0] + window[4]) * WEIGHTS[0]
                    + (window[1] + window[3]) * WEIGHTS[1]
                    + window[2] * WEIGHTS[2];
            }
            for x in (0..width).filter(|x| !inner.contains(x)) {
                out[x] = (0..5).map(|k| down[mirror(x, k, width)] * WEIGHTS[k]).sum();
            }
        },
    );
    out
}

impl EccLevel {
    /// Every sample with its horizontal and vertical gradient and its mask.
    fn texels(&self) -> Vec<[f32; 4]> {
        let (w, h) = (self.width, self.height);
        let mut texels = vec![[0.0; 4]; w * h];
        texels.par_chunks_mut(w).enumerate().for_each(|(y, out)| {
            let row = |y: usize| &self.image[y * w..][..w];
            let (above, here, below) = (row(y.saturating_sub(1)), row(y), row((y + 1).min(h - 1)));
            let mask = &self.mask[y * w..][..w];
            // OpenCV halves the one-sided differences at the borders.
            let down = if y > 0 && y + 1 < h { 0.5 } else { 0.25 };
            let samples = here.iter().zip(above).zip(below).zip(mask);
            for (out, (((&v, &above), &below), &mask)) in out.iter_mut().zip(samples) {
                *out = [v, 0.0, (below - above) * down, mask];
            }
            for (out, v) in out[1..].iter_mut().zip(here.windows(3)) {
                out[1] = (v[2] - v[0]) * 0.5;
            }
            out[0][1] = (here[1] - here[0]) * 0.25;
            out[w - 1][1] = (here[w - 1] - here[w - 2]) * 0.25;
        });
        texels
    }
}

/// Parameters of a homography, the most there are. Smaller motions leave the
/// rest of the arrays at zero.
const PARAMS: usize = 8;
/// Pixels evaluated together, so that their terms stay in the first cache.
const BLOCK: usize = 256;
/// Rows a thread takes at a time.
const ROWS: usize = 16;

impl EccMotion {
    fn params(self) -> usize {
        match self {
            Self::Translation => 2,
            Self::Euclidean => 3,
            Self::Affine => 6,
            Self::Homography => 8,
        }
    }
}

/// Sums over the pixels that both images have. `i` is the warped sample, `r`
/// the reference, `j` the derivatives of `i` by the parameters.
#[derive(Clone, Copy)]
struct Sums {
    count: f64,
    i: f64,
    r: f64,
    ii: f64,
    rr: f64,
    ir: f64,
    j: [f64; PARAMS],
    ji: [f64; PARAMS],
    jr: [f64; PARAMS],
    /// The upper triangle.
    jj: [[f64; PARAMS]; PARAMS],
}

impl Sums {
    const ZERO: Self = Self {
        count: 0.0,
        i: 0.0,
        r: 0.0,
        ii: 0.0,
        rr: 0.0,
        ir: 0.0,
        j: [0.0; PARAMS],
        ji: [0.0; PARAMS],
        jr: [0.0; PARAMS],
        jj: [[0.0; PARAMS]; PARAMS],
    };

    fn add(&mut self, other: &Self) {
        self.count += other.count;
        self.i += other.i;
        self.r += other.r;
        self.ii += other.ii;
        self.rr += other.rr;
        self.ir += other.ir;
        for k in 0..PARAMS {
            self.j[k] += other.j[k];
            self.ji[k] += other.ji[k];
            self.jr[k] += other.jr[k];
            for l in k..PARAMS {
                self.jj[k][l] += other.jj[k][l];
            }
        }
    }
}

/// One Gauss-Newton step. Returns the correlation before it.
fn step(
    map: &mut Matrix3<f64>,
    reference: &EccLevel,
    sample_width: usize,
    texels: &[[f32; 4]],
    motion: EccMotion,
) -> Result<f64> {
    // Every other row is enough for a large image.
    let stride = if reference.height < 200 { 1 } else { 2 };
    let first_rows: Vec<usize> = (0..reference.height).step_by(ROWS * stride).collect();
    // Collected, so that the order of the sum does not depend on the threads.
    let parts: Vec<Sums> = first_rows
        .par_iter()
        .map(|&first| {
            let mut sums = Sums::ZERO;
            let end = reference.height.min(first + ROWS * stride);
            for y in (first..end).step_by(stride) {
                add_row(&mut sums, map, reference, y, sample_width, texels, motion);
            }
            sums
        })
        .collect();
    let mut sums = Sums::ZERO;
    for part in &parts {
        sums.add(part);
    }

    let lost = || {
        Error::AlgorithmError(
            "ECC: the images do not overlap, are not alike or have too little texture".into(),
        )
    };
    if sums.count == 0.0 {
        return Err(lost());
    }
    let (mean_i, mean_r) = (sums.i / sums.count, sums.r / sums.count);
    let square_i = (sums.ii - sums.i * mean_i).max(0.0);
    let square_r = (sums.rr - sums.r * mean_r).max(0.0);
    let product = sums.ir - sums.i * mean_r;
    let correlation = product / (square_i.sqrt() * square_r.sqrt());
    if !correlation.is_finite() {
        return Err(lost());
    }

    let n = motion.params();
    // Unused parameters get the identity, and with it a step of zero.
    let hessian = SMatrix::<f64, PARAMS, PARAMS>::from_fn(|k, l| match (k.min(l), k.max(l)) {
        (k, l) if l < n => sums.jj[k][l],
        (k, l) => f64::from(k == l),
    });
    let project = |terms: &[f64; PARAMS], mean: f64| {
        SVector::<f64, PARAMS>::from_fn(|k, _| terms[k] - sums.j[k] * mean)
    };
    let (on_i, on_r) = (project(&sums.ji, mean_i), project(&sums.jr, mean_r));
    let inverse = hessian.try_inverse().ok_or_else(lost)?;
    let solved = inverse * on_i;
    // The contrast between the images that serves the correlation best.
    let above = square_i - on_i.dot(&solved);
    let below = product - on_r.dot(&solved);
    if below <= 0.0 {
        return Err(lost());
    }
    let update = inverse * (on_r * (above / below) - on_i);
    if !update.iter().all(|v| v.is_finite()) {
        return Err(lost());
    }
    apply(map, &update, motion);
    Ok(correlation)
}

fn apply(map: &mut Matrix3<f64>, update: &SVector<f64, PARAMS>, motion: EccMotion) {
    let columns = match motion {
        EccMotion::Translation => {
            map[(0, 2)] += update[0];
            map[(1, 2)] += update[1];
            return;
        }
        EccMotion::Euclidean => {
            let (sin, cos) = (map[(1, 0)].atan2(map[(0, 0)]) + update[0]).sin_cos();
            map[(0, 0)] = cos;
            map[(0, 1)] = -sin;
            map[(1, 0)] = sin;
            map[(1, 1)] = cos;
            map[(0, 2)] += update[1];
            map[(1, 2)] += update[2];
            return;
        }
        EccMotion::Affine => 2,
        EccMotion::Homography => 3,
    };
    for (k, &v) in update.iter().take(motion.params()).enumerate() {
        map[(k % columns, k / columns)] += v;
    }
}

/// The terms of [`BLOCK`] pixels, zero where a pixel does not count.
struct Block {
    x: [f32; BLOCK],
    /// Where the pixels are in the sample, and one over the denominator of a
    /// homography.
    sx: [f32; BLOCK],
    sy: [f32; BLOCK],
    inverse: [f32; BLOCK],
    /// The interpolated texels: sample, gradients, mask.
    i: [f32; BLOCK],
    gx: [f32; BLOCK],
    gy: [f32; BLOCK],
    seen: [f32; BLOCK],
    r: [f32; BLOCK],
    j: [[f32; BLOCK]; PARAMS],
}

fn add_row(
    sums: &mut Sums,
    map: &Matrix3<f64>,
    reference: &EccLevel,
    y: usize,
    width: usize,
    texels: &[[f32; 4]],
    motion: EccMotion,
) {
    let zeros = [0.0; BLOCK];
    let mut b = Block {
        x: zeros,
        sx: zeros,
        sy: zeros,
        inverse: zeros,
        i: zeros,
        gx: zeros,
        gy: zeros,
        seen: zeros,
        r: zeros,
        j: [zeros; PARAMS],
    };
    let m: [[f32; 3]; 3] = std::array::from_fn(|k| std::array::from_fn(|l| map[(k, l)] as f32));
    let row = y * reference.width..(y + 1) * reference.width;
    let image = reference.image[row.clone()].chunks(BLOCK);
    let mask = reference.mask[row].chunks(BLOCK);
    for (block, (image, mask)) in image.zip(mask).enumerate() {
        for (k, x) in b.x.iter_mut().enumerate() {
            *x = (block * BLOCK + k) as f32;
        }
        b.r[..image.len()].copy_from_slice(image);
        b.seen[..mask.len()].copy_from_slice(mask);
        // The end of the last block does not count.
        b.seen[mask.len()..].fill(0.0);
        dispatch!(Level::new(), simd => {
            b.place(simd, &m, y as f32, motion);
            b.sample(simd, width, texels);
            b.differentiate(simd, &m, y as f32, motion);
            b.add_to(simd, sums, motion.params());
        });
    }
}

/// The steps of [`add_row`], inlined into the code for each instruction set.
impl Block {
    #[inline(always)]
    fn place<S: Simd>(&mut self, simd: S, m: &[[f32; 3]; 3], y: f32, motion: EccMotion) {
        let along = [m[0][0], m[1][0], m[2][0]];
        let start: [f32; 3] = std::array::from_fn(|k| y * m[k][1] + m[k][2]);
        let x = self.x.as_chunks::<8>().0.iter();
        let sx = self.sx.as_chunks_mut::<8>().0.iter_mut();
        let sy = self.sy.as_chunks_mut::<8>().0.iter_mut();
        let inverse = self.inverse.as_chunks_mut::<8>().0.iter_mut();
        for (((x, sx), sy), inverse) in x.zip(sx).zip(sy).zip(inverse) {
            let x = f32x8::load_array_ref(simd, x);
            let (mut u, mut v) = (x * along[0] + start[0], x * along[1] + start[1]);
            if motion == EccMotion::Homography {
                let one = f32x8::splat(simd, 1.0) / (x * along[2] + start[2]);
                u *= one;
                v *= one;
                one.store_array(inverse);
            }
            u.store_array(sx);
            v.store_array(sy);
        }
    }

    /// Interpolate the texels. A pixel counts when the four around it do.
    #[inline(always)]
    fn sample<S: Simd>(&mut self, simd: S, width: usize, texels: &[[f32; 4]]) {
        let (right, bottom) = ((width - 1) as f32, (texels.len() / width - 1) as f32);
        for k in 0..BLOCK {
            let (sx, sy) = (self.sx[k], self.sy[k]);
            // Not a number is outside, too.
            let inside = sx >= 0.0 && sx < right && sy >= 0.0 && sy < bottom;
            let mut texel = [0.0; 4];
            if inside && self.seen[k] != 0.0 {
                let (x, y) = (sx as usize, sy as usize);
                let (dx, dy) = (sx - x as f32, sy - y as f32);
                let top = &texels[y * width + x..][..2];
                let low = &texels[(y + 1) * width + x..][..2];
                let [a, b] = [&top[0], &top[1]].map(
                    #[inline(always)]
                    |t| f32x4::load_array_ref(simd, t),
                );
                let [c, d] = [&low[0], &low[1]].map(
                    #[inline(always)]
                    |t| f32x4::load_array_ref(simd, t),
                );
                if top[0][3] * top[1][3] * low[0][3] * low[1][3] != 0.0 {
                    let above = a * (1.0 - dx) + b * dx;
                    let below = c * (1.0 - dx) + d * dx;
                    (above * (1.0 - dy) + below * dy).store_array(&mut texel);
                    texel[3] = 1.0;
                }
            }
            self.i[k] = texel[0];
            self.gx[k] = texel[1];
            self.gy[k] = texel[2];
            self.seen[k] = texel[3];
            self.r[k] *= texel[3];
        }
    }

    /// The derivatives of the sample by the parameters, in the order of
    /// [`apply`].
    #[inline(always)]
    fn differentiate<S: Simd>(&mut self, simd: S, m: &[[f32; 3]; 3], y: f32, motion: EccMotion) {
        for k in (0..BLOCK).step_by(8) {
            let (x, gx, gy) = (
                eight(simd, &self.x, k),
                eight(simd, &self.gx, k),
                eight(simd, &self.gy, k),
            );
            let mut out = [f32x8::splat(simd, 0.0); PARAMS];
            match motion {
                EccMotion::Translation => {
                    out[0] = gx;
                    out[1] = gy;
                }
                EccMotion::Euclidean => {
                    let (cos, sin) = (m[0][0], m[1][0]);
                    out[0] = gy * (x * cos - y * sin) - gx * (x * sin + y * cos);
                    out[1] = gx;
                    out[2] = gy;
                }
                EccMotion::Affine => {
                    out[0] = gx * x;
                    out[1] = gy * x;
                    out[2] = gx * y;
                    out[3] = gy * y;
                    out[4] = gx;
                    out[5] = gy;
                }
                EccMotion::Homography => {
                    let inverse = eight(simd, &self.inverse, k);
                    let (gx, gy) = (gx * inverse, gy * inverse);
                    let gz = -(gx * eight(simd, &self.sx, k) + gy * eight(simd, &self.sy, k));
                    out[0] = gx * x;
                    out[1] = gy * x;
                    out[2] = gz * x;
                    out[3] = gx * y;
                    out[4] = gy * y;
                    out[5] = gz * y;
                    out[6] = gx;
                    out[7] = gy;
                }
            }
            for (j, v) in self.j.iter_mut().zip(out).take(motion.params()) {
                v.store_slice(&mut j[k..k + 8]);
            }
        }
    }

    #[inline(always)]
    fn add_to<S: Simd>(&self, simd: S, sums: &mut Sums, params: usize) {
        sums.count += dot(simd, &self.seen, &self.seen);
        sums.i += dot(simd, &self.i, &self.seen);
        sums.r += dot(simd, &self.r, &self.seen);
        sums.ii += dot(simd, &self.i, &self.i);
        sums.rr += dot(simd, &self.r, &self.r);
        sums.ir += dot(simd, &self.i, &self.r);
        for (k, j) in self.j[..params].iter().enumerate() {
            sums.j[k] += dot(simd, j, &self.seen);
            sums.ji[k] += dot(simd, j, &self.i);
            sums.jr[k] += dot(simd, j, &self.r);
            for (l, other) in self.j[..params].iter().enumerate().skip(k) {
                sums.jj[k][l] += dot(simd, j, other);
            }
        }
    }
}

/// Eight values of a block from `k` on.
#[inline(always)]
fn eight<S: Simd>(simd: S, v: &[f32; BLOCK], k: usize) -> f32x8<S> {
    f32x8::from_slice(simd, &v[k..k + 8])
}

#[inline(always)]
fn dot<S: Simd>(simd: S, a: &[f32; BLOCK], b: &[f32; BLOCK]) -> f64 {
    let mut sum = [f32x8::splat(simd, 0.0); 4];
    for (a, b) in a.as_chunks::<32>().0.iter().zip(b.as_chunks::<32>().0) {
        let parts = a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0);
        for (sum, (a, b)) in sum.iter_mut().zip(parts) {
            *sum += f32x8::load_array_ref(simd, a) * f32x8::load_array_ref(simd, b);
        }
    }
    let [a, b, c, d] = sum;
    f64::from(((a + b) + (c + d)).reduce_sum())
}
