//! Core types for Gaussian Splatting
//!
//! This module provides the fundamental data structures for 3D Gaussian Splatting,
//! a novel approach to novel view synthesis that represents scenes as a collection
//! of 3D Gaussians instead of traditional meshes or point clouds.
//!
//! ## Overview
//!
//! Gaussian Splatting works by:
//! 1. Representing the scene as a set of 3D Gaussians (ellipsoids)
//! 2. Each Gaussian has position, scale, rotation, opacity, and color (via Spherical Harmonics)
//! 3. Rendering is done by projecting Gaussians to 2D and blending them
//! 4. The system is differentiable, allowing optimization from image observations
//!
//! ## Key Types
//!
//! - [`Gaussian`]: A single 3D Gaussian with position, scale, rotation, opacity, and SH coefficients
//! - [`GaussianCloud`]: A collection of Gaussians representing a scene
//! - [`SphericalHarmonics`]: View-dependent color representation using SH basis functions
//! - [`ProjectedGaussian`]: A Gaussian projected into 2D screen space for rendering
//!
//! ## Example
//!
//! ```rust
//! use cv_rendering::gaussian_splatting::{Gaussian, GaussianCloud};
//! use nalgebra::{Point3, Vector3, Vector4};
//!
//! // Create a single Gaussian
//! let gaussian = Gaussian::new(
//!     Point3::new(0.0, 0.0, 0.0),  // Position
//!     Vector3::new(0.1, 0.1, 0.1), // Scale
//!     Vector4::new(0.0, 0.0, 0.0, 1.0), // Rotation (quaternion)
//!     Vector3::new(0.8, 0.5, 0.3),  // Color (RGB)
//! );
//!
//! // Create a cloud and add the Gaussian
//! let mut cloud = GaussianCloud::new();
//! cloud.push(gaussian);
//!
//! println!("Cloud has {} gaussians", cloud.num_gaussians());
//! ```

use cv_core::{Error, PointCloud};
use cv_math::spatial::KDTree;
use nalgebra::{Matrix3, Matrix3x4, Point3, Vector2, Vector3, Vector4};
use rayon::prelude::*;

/// Normalisation constants of the real spherical harmonics of bands 1-3, with
/// the sign of the Condon-Shortley phase. See [`SphericalHarmonics::eval`].
const SH_C1: f32 = 0.488_602_5;
const SH_C2: [f32; 5] = [
    1.092_548_4,
    -1.092_548_4,
    0.315_391_57,
    -1.092_548_4,
    0.546_274_2,
];
const SH_C3: [f32; 7] = [
    -0.590_043_6,
    2.890_611_4,
    -0.457_045_8,
    0.373_176_33,
    -0.457_045_8,
    1.445_305_7,
    -0.590_043_6,
];

/// Spherical Harmonics (SH) coefficients for view-dependent color
///
/// SH provides a compact representation of view-dependent lighting effects.
/// The color of a Gaussian depends on the viewing direction through these coefficients.
///
/// Degree 0 (DC): 1 coefficient per channel (constant color)
/// Degree 1: 4 coefficients per channel
/// Degree 2: 9 coefficients per channel
/// Degree n: (n+1)² coefficients per channel
///
/// Higher degrees allow more complex view-dependent effects like specular reflections.
#[derive(Clone, Debug, PartialEq)]
pub struct SphericalHarmonics {
    /// The SH coefficients stored as [R0, G0, B0, R1, G1, B1, ...]
    pub coeffs: Vec<f32>,
    /// The SH degree (0, 1, 2, or 3 typically)
    pub degree: usize,
}

impl SphericalHarmonics {
    pub fn new(degree: usize) -> Self {
        // Every one of the (degree+1)² SH basis functions stores an R, G and B
        // coefficient, so allocate 3× that many. `dc()` reads coeffs[0..3] and
        // `eval()` (degree >= 1) reads coeffs[3..12], both of which must be in
        // bounds.
        let num_coeffs = 3 * (degree + 1) * (degree + 1);
        Self {
            coeffs: vec![0.0; num_coeffs],
            degree,
        }
    }

    pub fn from_dc(dc: Vector3<f32>) -> Self {
        // For RGB DC coefficients, we need at least 3 values
        // Using degree 0 gives us (0+1)^2 = 1 coefficient which is not enough
        // So we store DC as first 3 coefficients manually
        Self {
            coeffs: vec![dc.x, dc.y, dc.z],
            degree: 0,
        }
    }

    /// The degree-0 (DC) colour, or black when no DC coefficient is present.
    ///
    /// `coeffs` is a public `Vec`, so it can be empty; indexing `[0..3]` into an
    /// empty vector is a panic. A descriptor with no DC term evaluates to black,
    /// which is what an all-zero histogram means too, so the fallback is the same
    /// answer rather than a fabricated one.
    pub fn dc(&self) -> Vector3<f32> {
        Vector3::new(
            self.coeffs.first().copied().unwrap_or(0.0),
            self.coeffs.get(1).copied().unwrap_or(0.0),
            self.coeffs.get(2).copied().unwrap_or(0.0),
        )
    }

    /// The highest band [`eval`](Self::eval) uses: `degree`, limited to 3 and to
    /// the bands `coeffs` really holds. Above 0 the colour depends on the
    /// viewing direction.
    pub fn evaluated_degree(&self) -> usize {
        // `degree` is a public field and the coefficient buffer is sized
        // separately, so the two can disagree. `from_dc` allocates exactly the
        // 3 DC coefficients; setting `degree = 1` afterwards - a one-line field
        // write on a public struct, and `PartialEq`/`Clone`/`Debug` all leave the
        // fields open - left `eval` reading `coeffs[3..12]` out of a 3-element
        // vector. Measured: `index out of bounds: the len is 3 but the index is 3`,
        // i.e. a panic on ordinary malformed input from a public method.
        //
        // Which coefficients are *available* is a fact about the buffer, so the
        // available degree is derived from the length rather than trusted from
        // the field. `SphericalHarmonics::new(n)` stores `3 * (n + 1)^2`
        // coefficients, and the evaluation of degrees up to `n` reads exactly
        // that many, so `available` is the largest `n` whose allocation fits in
        // `coeffs.len()`. A caller that declares a degree it did not supply gets
        // the DC term and whatever the buffer really holds, which is the true
        // answer for the data given.
        let available = match self.coeffs.len() {
            48.. => 3,
            27.. => 2,
            12.. => 1,
            _ => 0,
        };
        self.degree.min(available)
    }

    /// The colour seen along `view_dir`, which points from the camera to the
    /// Gaussian in world coordinates and need not be a unit vector.
    ///
    /// The basis functions are the real spherical harmonics
    ///
    /// ```text
    /// Y(l, 0),   sqrt(2) Re Y(l, m) for m > 0,   sqrt(2) Im Y(l, |m|) for m < 0
    /// ```
    ///
    /// of the complex `Y` with the Condon-Shortley phase, ordered by `l` and then
    /// `m = -l..l`, which is the convention of 3DGS files. The result is not
    /// clamped: strong higher bands can take a channel below 0 or above 1.
    ///
    /// ```
    /// use cv_rendering::gaussian_splatting::SphericalHarmonics;
    /// use nalgebra::Vector3;
    ///
    /// let mut sh = SphericalHarmonics::new(1);
    /// sh.coeffs[6] = 1.0; // red, l = 1, m = 0: sqrt(3 / (4 pi)) z
    /// assert!((sh.eval(Vector3::z()).x - 0.4886025).abs() < 1e-6);
    /// assert!((sh.eval(-Vector3::z()).x + 0.4886025).abs() < 1e-6);
    /// ```
    pub fn eval(&self, view_dir: Vector3<f32>) -> Vector3<f32> {
        let mut result = self.dc();
        let degree = self.evaluated_degree();
        if degree == 0 {
            return result;
        }

        // Coefficients are interleaved per basis function ([R_k, G_k, B_k]);
        // the DC term above is already stored as a colour (0.5 + C0 * f_dc, see
        // `io.rs`), so the higher bands add to it directly. This used to mix
        // basis functions across channels (the R channel got y, x*y and 3z^2-1
        // terms; G and B others), with no basis constants and no band 3.
        let n = view_dir.norm();
        let direction = if n > 0.0 && n.is_finite() {
            view_dir / n
        } else {
            view_dir
        };
        let (x, y, z) = (direction.x, direction.y, direction.z);
        let (xx, yy, zz) = (x * x, y * y, z * z);
        let mut basis = [0.0f32; 15];
        basis[..3].copy_from_slice(&[-SH_C1 * y, SH_C1 * z, -SH_C1 * x]);
        if degree >= 2 {
            basis[3..8].copy_from_slice(&[
                SH_C2[0] * x * y,
                SH_C2[1] * y * z,
                SH_C2[2] * (2.0 * zz - xx - yy),
                SH_C2[3] * x * z,
                SH_C2[4] * (xx - yy),
            ]);
        }
        if degree >= 3 {
            basis[8..].copy_from_slice(&[
                SH_C3[0] * y * (3.0 * xx - yy),
                SH_C3[1] * x * y * z,
                SH_C3[2] * y * (4.0 * zz - xx - yy),
                SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
                SH_C3[4] * x * (4.0 * zz - xx - yy),
                SH_C3[5] * z * (xx - yy),
                SH_C3[6] * x * (xx - 3.0 * yy),
            ]);
        }
        let used = (degree + 1) * (degree + 1) - 1;
        for (b, coeffs) in basis[..used].iter().zip(self.coeffs[3..].chunks_exact(3)) {
            result.x += b * coeffs[0];
            result.y += b * coeffs[1];
            result.z += b * coeffs[2];
        }

        result
    }
}

pub(crate) fn unit_quaternion(q: &Vector4<f32>) -> Vector4<f32> {
    let n = q.norm();
    if n.is_finite() && n > 0.0 {
        q / n
    } else {
        Vector4::new(0.0, 0.0, 0.0, 1.0)
    }
}

#[derive(Clone, Debug)]
pub struct Gaussian {
    pub position: Point3<f32>,
    pub scale: Vector3<f32>,
    pub rotation: Vector4<f32>,
    pub opacity: f32,
    pub spherical_harmonics: SphericalHarmonics,
    pub features: Vector3<f32>,
}

impl Gaussian {
    pub fn new(
        position: Point3<f32>,
        scale: Vector3<f32>,
        rotation: Vector4<f32>,
        color: Vector3<f32>,
    ) -> Self {
        let opacity = 0.5;
        Self {
            position,
            scale: scale.map(|s| s.max(0.0001)),
            // Not `rotation.normalize()`: that divides by zero for a zero
            // quaternion and stores NaN in a public field. See `unit_quaternion`.
            rotation: unit_quaternion(&rotation),
            opacity,
            spherical_harmonics: SphericalHarmonics::from_dc(color),
            features: Vector3::zeros(),
        }
    }

    pub fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity.clamp(0.0, 1.0);
        self
    }

    pub fn with_features(mut self, features: Vector3<f32>) -> Self {
        self.features = features;
        self
    }

    pub fn scale_matrix(&self) -> Matrix3<f32> {
        Matrix3::from_diagonal(&self.scale)
    }

    /// The stored rotation as a unit quaternion, or the identity when it specifies
    /// no rotation.
    ///
    /// **`rotation` is a public field**, so a non-unit quaternion is reachable
    /// without going through `Gaussian::new` — a deserialised file, or a field
    /// overwritten directly, which is the same reachability argument
    /// `inverse_covariance` documents. The matrix formula below is the *unit* form:
    /// fed a quaternion of norm 2 it produced a matrix of determinant **10.08**
    /// instead of 1, and a covariance 16x too large, with nothing to indicate it. A
    /// slightly denormalised quaternion (norm 0.9999) is benign by comparison, which
    /// is why this survived: the error grows as the square of the norm.
    ///
    /// Normalising is not a repair of bad input. A quaternion and any positive
    /// multiple of it denote the **same** rotation, so the normalised value is what
    /// the caller meant, and this is a derivation rather than a guess.
    ///
    /// A quaternion of norm zero denotes no rotation at all, and `normalize()` on it
    /// divides by zero and returns NaN — which propagates through the covariance into
    /// the tile. There is no rotation to derive from it, so the identity is used.
    /// That one *is* a choice rather than a derivation, and it is the only such
    /// substitution here.
    ///
    /// The body lives at module scope as [`unit_quaternion`] so that
    /// `optimize::GaussianOptimizer::step` reaches the same decision for the same
    /// reason rather than re-deriving it.
    fn unit_quaternion(&self) -> Vector4<f32> {
        unit_quaternion(&self.rotation)
    }

    pub fn rotation_matrix(&self) -> Matrix3<f32> {
        // Normalised here, not merely in the constructor: `rotation` is public, and
        // the formula below is only a rotation for a unit quaternion. See
        // `unit_quaternion`.
        let q = self.unit_quaternion();
        let x = q[0];
        let y = q[1];
        let z = q[2];
        let w = q[3];

        Matrix3::new(
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        )
    }

    pub fn covariance(&self) -> Matrix3<f32> {
        let r = self.rotation_matrix();
        let s = self.scale_matrix();
        r * s * s * r.transpose()
    }

    /// Inverse covariance, or `None` when the covariance is singular.
    ///
    /// This was `try_inverse().unwrap_or(Matrix3::zeros())`, and the zero matrix
    /// is not a neutral fallback - it is read as "this splat has no extent", so
    /// the conic evaluation collapses it. `Gaussian::new` clamps scale to
    /// `>= 1e-4`, so a singular covariance only arises from a splat built outside
    /// that constructor - a deserialised file, or a field overwritten directly.
    ///
    /// Reporting absence lets the caller skip the splat, which is right: a splat
    /// with no invertible covariance has no defined footprint.
    pub fn inverse_covariance(&self) -> Option<Matrix3<f32>> {
        self.covariance().try_inverse()
    }

    /// Project into the image of a pinhole camera with the world-to-camera pose
    /// `view_matrix`. The colour is that of the direction the camera sees the
    /// Gaussian from.
    pub fn project(
        &self,
        view_matrix: &Matrix3x4<f32>,
        focal_x: f32,
        focal_y: f32,
        cx: f32,
        cy: f32,
    ) -> ProjectedGaussian {
        let pos = self.position.coords;
        let view_pos = Vector3::new(
            view_matrix[(0, 0)] * pos.x
                + view_matrix[(0, 1)] * pos.y
                + view_matrix[(0, 2)] * pos.z
                + view_matrix[(0, 3)],
            view_matrix[(1, 0)] * pos.x
                + view_matrix[(1, 1)] * pos.y
                + view_matrix[(1, 2)] * pos.z
                + view_matrix[(1, 3)],
            view_matrix[(2, 0)] * pos.x
                + view_matrix[(2, 1)] * pos.y
                + view_matrix[(2, 2)] * pos.z
                + view_matrix[(2, 3)],
        );
        let depth = view_pos[2];

        if depth <= 0.0 {
            return ProjectedGaussian::invalid();
        }

        // Pinhole: u = fx * X/Z + cx, v = fy * Y/Z + cy. One focal length and
        // the image centre are that formula only when fx = fy and the principal
        // point is (width/2, height/2).
        let px = view_pos[0] / depth * focal_x + cx;
        let py = view_pos[1] / depth * focal_y + cy;

        let cov = self.covariance();

        // Screen-space Jacobian of (u, v, 1/Z). The principal point is constant,
        // so only the two focal lengths appear, and they scale different rows.
        let jw = Matrix3::new(
            focal_x / depth,
            0.0,
            -focal_x * view_pos[0] / (depth * depth),
            0.0,
            focal_y / depth,
            -focal_y * view_pos[1] / (depth * depth),
            0.0,
            0.0,
            1.0 / depth,
        );

        // The covariance must be brought into the CAMERA frame before `jw` is applied.
        //
        // `cov` is `self.covariance()`, which is the world-space covariance
        // `R S Sᵀ Rᵀ`, while `jw` is the Jacobian of camera-space -> screen: it is
        // built from `view_pos`, which is in camera coordinates. Composing the two
        // directly mixes frames, and the symptom is that the projected splat depends
        // on the world frame rather than only on the relative geometry.
        //
        // Measured: rotating the world *and the camera together* - which must leave
        // the image identical - changed the screen-space covariance by `3.517874e3`
        // while leaving the centre exact. The centre was already frame-independent
        // because it goes through the full view matrix; only the covariance skipped
        // the rotation.
        //
        // With `R_view` applied the result is invariant: under a world rotation `A`
        // the covariance becomes `A C Aᵀ` and the view rotation becomes `R Aᵀ`, so
        // `R Aᵀ (A C Aᵀ) A Rᵀ = R C Rᵀ`, unchanged.
        let r_view = Matrix3::new(
            view_matrix[(0, 0)],
            view_matrix[(0, 1)],
            view_matrix[(0, 2)],
            view_matrix[(1, 0)],
            view_matrix[(1, 1)],
            view_matrix[(1, 2)],
            view_matrix[(2, 0)],
            view_matrix[(2, 1)],
            view_matrix[(2, 2)],
        );
        let cov_camera = r_view * cov * r_view.transpose();

        let screen_cov = jw * cov_camera * jw.transpose();

        // From the camera centre to the Gaussian, in the world frame that the
        // harmonics are defined in: `R_view^T (R_view p + t) = p - centre`.
        let view_direction = r_view.tr_mul(&view_pos);

        ProjectedGaussian {
            center: Vector2::new(px, py),
            covariance: screen_cov,
            depth,
            opacity: self.opacity,
            color: self.spherical_harmonics.eval(view_direction),
            rotation: self.rotation,
            scale: self.scale,
            features: self.features,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ProjectedGaussian {
    pub center: Vector2<f32>,
    pub covariance: Matrix3<f32>,
    pub depth: f32,
    pub opacity: f32,
    pub color: Vector3<f32>,
    pub rotation: Vector4<f32>,
    pub scale: Vector3<f32>,
    pub features: Vector3<f32>,
}

impl ProjectedGaussian {
    pub fn invalid() -> Self {
        Self {
            center: Vector2::new(f32::MAX, f32::MAX),
            covariance: Matrix3::zeros(),
            depth: f32::MAX,
            opacity: 0.0,
            color: Vector3::zeros(),
            rotation: Vector4::new(0.0, 0.0, 0.0, 1.0),
            scale: Vector3::new(1.0, 1.0, 1.0),
            features: Vector3::zeros(),
        }
    }

    pub fn is_valid(&self) -> bool {
        self.depth > 0.0 && self.depth < f32::MAX && self.opacity > 0.001
    }

    /// Inverse of the 2-D screen-space covariance, or `None` when singular.
    ///
    /// The zero-matrix fallback this replaces was actively wrong rather than
    /// merely uninformative. The rasterizer reads the inverse to evaluate
    ///
    /// ```text
    /// mahalanobis = a·dx² + 2b·dx·dy + c·dy²
    /// ```
    ///
    /// and every coefficient of a zero matrix is 0, so `mahalanobis` was 0 at
    /// **every** pixel, and `alpha = exp(-0.5·0)·opacity` came out at full
    /// opacity across the splat's whole tile - measured 0.8 at pixel offsets of
    /// (0,0), (10,10), (100,100) and (1000,1000) alike. A splat with no defined
    /// footprint painted the entire tile instead of vanishing.
    ///
    /// A needle thinner than about 1/300 of its length is inverted as one of that
    /// width, and a splat smaller than a millionth of a pixel as one of that size,
    /// so that the inverse is finite. The true width of a needle is lost in the rounding of the covariance, which
    /// left the inverse with a negative eigenvalue at a third of all angles:
    /// `mahalanobis` was then negative away from the needle, and the splat
    /// painted the whole image.
    pub fn inv_cov_2d(&self) -> Option<Matrix3<f32>> {
        /// Smallest variance kept, as a fraction of the sum of both.
        const MIN_SHARE: f64 = 1e-5;
        /// Smallest variance kept, in square pixels.
        const MIN_VARIANCE: f64 = 1e-12;
        let entry = |i, j| f64::from(self.covariance[(i, j)]);
        let (a, b, d) = (entry(0, 0), entry(0, 1), entry(1, 1));
        if !(a > 0.0 && d > 0.0) {
            return None;
        }
        let trace = a + d;
        let smallest = (a * d - b * b) / trace;
        let least = (MIN_SHARE * trace).max(MIN_VARIANCE);
        // More than rounding below zero: not a covariance.
        if smallest < -least {
            return None;
        }
        let widened = (least - smallest).max(0.0);
        let (a, d) = (a + widened, d + widened);
        let det = a * d - b * b;
        (det > 0.0 && det.is_finite()).then(|| {
            let [p, q, r] = [d / det, -b / det, a / det].map(|v| v as f32);
            Matrix3::new(p, q, 0.0, q, r, 0.0, 0.0, 0.0, 1.0)
        })
    }
}

pub struct GaussianCloud {
    pub gaussians: Vec<Gaussian>,
    pub active_indices: Vec<usize>,
}

impl GaussianCloud {
    pub fn new() -> Self {
        Self {
            gaussians: Vec::new(),
            active_indices: Vec::new(),
        }
    }

    pub fn from_gaussians(gaussians: Vec<Gaussian>) -> Self {
        let active_indices = (0..gaussians.len()).collect();
        Self {
            gaussians,
            active_indices,
        }
    }

    /// A cloud to start training from: one ball per point, with the colour of the
    /// point (grey without colours) and an opacity of 0.1.
    ///
    /// The radius is the root mean square distance to the three nearest points,
    /// so the balls just cover a sampled surface. This is the start of Kerbl et
    /// al. 2023, §5.1.
    ///
    /// # Errors
    /// If there are fewer than two points, a coordinate is not finite, or the
    /// colours do not match the points.
    ///
    /// # Example
    /// ```
    /// use cv_core::PointCloud;
    /// use cv_rendering::gaussian_splatting::GaussianCloud;
    /// use nalgebra::Point3;
    ///
    /// let line = (0..5).map(|i| Point3::new(i as f32, 0.0, 0.0)).collect();
    /// let cloud = GaussianCloud::from_points(&PointCloud::new(line))?;
    /// // Neighbours of the middle point at 1, 1 and 2: sqrt((1 + 1 + 4) / 3).
    /// assert!((cloud.gaussians[2].scale.x - 2f32.sqrt()).abs() < 1e-6);
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn from_points(cloud: &PointCloud) -> cv_core::Result<Self> {
        const NEIGHBOURS: usize = 3;
        let points = &cloud.points;
        if points.len() < 2 || points.iter().any(|p| !p.iter().all(|c| c.is_finite())) {
            return Err(Error::InvalidInput(format!(
                "splats need at least two finite points to start from, got {}",
                points.len()
            )));
        }
        if let Some(colors) = &cloud.colors
            && colors.len() != points.len()
        {
            return Err(Error::DimensionMismatch(format!(
                "{} colours for {} points",
                colors.len(),
                points.len()
            )));
        }
        let coordinates: Vec<Vec<f64>> = points
            .iter()
            .map(|p| p.iter().map(|&c| f64::from(c)).collect())
            .collect();
        let tree = KDTree::new(&coordinates).map_err(Error::InvalidInput)?;
        let radii: Vec<f32> = coordinates
            .par_iter()
            .enumerate()
            .map(|(i, p)| {
                let nearest = tree.query(p, NEIGHBOURS + 1);
                let others = nearest.iter().filter(|n| n.0 != i).take(NEIGHBOURS);
                let squared: Vec<f64> = others.map(|n| n.1 * n.1).collect();
                (squared.iter().sum::<f64>() / squared.len() as f64).sqrt() as f32
            })
            .collect();
        // Points at one place would get the radius 0, which cannot grow.
        let smallest = 1e-3 * radii.iter().sum::<f32>() / radii.len() as f32;
        let gaussians = points
            .iter()
            .zip(&radii)
            .enumerate()
            .map(|(i, (&position, radius))| Gaussian {
                position,
                // Not through `Gaussian::new`, which limits the scale to 1e-4:
                // the unit of a reconstruction is arbitrary.
                scale: Vector3::repeat(radius.max(smallest).max(f32::MIN_POSITIVE)),
                rotation: Vector4::new(0.0, 0.0, 0.0, 1.0),
                opacity: 0.1,
                spherical_harmonics: SphericalHarmonics::from_dc(match &cloud.colors {
                    Some(colors) => colors[i].coords,
                    None => Vector3::repeat(0.5),
                }),
                features: Vector3::zeros(),
            })
            .collect();
        Ok(Self::from_gaussians(gaussians))
    }

    pub fn push(&mut self, gaussian: Gaussian) -> usize {
        let idx = self.gaussians.len();
        self.gaussians.push(gaussian);
        self.active_indices.push(idx);
        idx
    }

    /// Removes the Gaussian at `idx`.
    ///
    /// Out-of-range indices are ignored rather than passed to `Vec::swap_remove`,
    /// which panics. Measured on a one-element cloud: `remove(5)` aborted with
    /// `swap_remove index (is 5) should be < len (is 1)`. A stale index after
    /// someone else's edit to `gaussians` is ordinary input for a public method
    /// that takes a bare `usize`, and it took the whole process down.
    pub fn remove(&mut self, idx: usize) {
        if idx >= self.gaussians.len() {
            return;
        }
        // `swap_remove` moves the last element into slot `idx`; remember its
        // old index so we can re-register it in `active_indices`.
        let last = self.gaussians.len() - 1;
        self.gaussians.swap_remove(idx);

        // Drop the removed element's entry from the active set.
        if let Some(pos) = self.active_indices.iter().position(|&i| i == idx) {
            self.active_indices.swap_remove(pos);
        }

        // If a different element was moved into `idx`, point its active entry
        // at the new location.
        if idx != last {
            for i in &mut self.active_indices {
                if *i == last {
                    *i = idx;
                }
            }
        }
    }

    pub fn active(&self) -> &[Gaussian] {
        &self.gaussians
    }

    pub fn num_gaussians(&self) -> usize {
        self.gaussians.len()
    }

    pub fn num_active(&self) -> usize {
        self.active_indices.len()
    }

    pub fn clear_inactive(&mut self) {
        self.gaussians.retain(|g| g.opacity > 0.001);
        self.active_indices = (0..self.gaussians.len()).collect();
    }

    pub fn filter_by_opacity(&mut self, threshold: f32) {
        self.gaussians.retain(|g| g.opacity > threshold);
        self.active_indices = (0..self.gaussians.len()).collect();
    }

    pub fn normalize_opacity(&mut self) {
        for g in &mut self.gaussians {
            g.opacity = 1.0 - (-g.opacity).exp();
        }
    }
}

impl Default for GaussianCloud {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spherical_harmonics_new() {
        // Degree 0 stores 3 DC coefficients; `dc()` must not panic.
        let sh = SphericalHarmonics::new(0);
        assert_eq!(sh.degree, 0);
        assert_eq!(sh.coeffs.len(), 3);
        assert_eq!(sh.dc(), Vector3::zeros());

        // Degree 1 stores 3 * 2² = 12 coefficients; `eval()` reads up to
        // index 11 and must not panic.
        let sh = SphericalHarmonics::new(1);
        assert_eq!(sh.degree, 1);
        assert_eq!(sh.coeffs.len(), 12);
        let _ = sh.eval(Vector3::new(1.0, 0.0, 0.0));
    }

    #[test]
    fn test_spherical_harmonics_from_dc() {
        let dc = Vector3::new(0.5, 0.6, 0.7);
        let sh = SphericalHarmonics::from_dc(dc);
        assert_eq!(sh.degree, 0);
        assert_eq!(sh.dc(), dc);
    }

    #[test]
    fn test_gaussian_new() {
        let position = Point3::new(1.0, 2.0, 3.0);
        let scale = Vector3::new(0.1, 0.2, 0.3);
        let rotation = Vector4::new(0.0, 0.0, 0.0, 1.0);
        let color = Vector3::new(0.8, 0.5, 0.3);

        let gaussian = Gaussian::new(position, scale, rotation, color);

        assert_eq!(gaussian.position, position);
        assert_eq!(gaussian.scale, scale);
        assert!((gaussian.rotation.norm() - 1.0).abs() < 1e-6);
        assert_eq!(gaussian.opacity, 0.5);
        assert_eq!(gaussian.spherical_harmonics.dc(), color);
    }

    #[test]
    fn test_gaussian_with_opacity() {
        let gaussian = Gaussian::new(
            Point3::origin(),
            Vector3::new(0.1, 0.1, 0.1),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.5, 0.5, 0.5),
        )
        .with_opacity(0.8);

        assert!((gaussian.opacity - 0.8).abs() < 1e-6);
    }

    #[test]
    fn test_gaussian_scale_matrix() {
        let scale = Vector3::new(1.0, 2.0, 3.0);
        let gaussian = Gaussian::new(
            Point3::origin(),
            scale,
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.5, 0.5, 0.5),
        );

        let scale_matrix = gaussian.scale_matrix();
        assert_eq!(scale_matrix[(0, 0)], 1.0);
        assert_eq!(scale_matrix[(1, 1)], 2.0);
        assert_eq!(scale_matrix[(2, 2)], 3.0);
    }

    #[test]
    fn test_gaussian_rotation_matrix() {
        let gaussian = Gaussian::new(
            Point3::origin(),
            Vector3::new(1.0, 1.0, 1.0),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.5, 0.5, 0.5),
        );

        let rot_mat = gaussian.rotation_matrix();
        // Identity rotation should give identity matrix
        assert!((rot_mat[(0, 0)] - 1.0).abs() < 1e-6);
        assert!((rot_mat[(1, 1)] - 1.0).abs() < 1e-6);
        assert!((rot_mat[(2, 2)] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_gaussian_covariance() {
        let gaussian = Gaussian::new(
            Point3::origin(),
            Vector3::new(1.0, 2.0, 3.0),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.5, 0.5, 0.5),
        );

        let cov = gaussian.covariance();
        // For identity rotation, covariance should be scale^2 on diagonal
        assert!((cov[(0, 0)] - 1.0).abs() < 1e-5);
        assert!((cov[(1, 1)] - 4.0).abs() < 1e-5);
        assert!((cov[(2, 2)] - 9.0).abs() < 1e-5);
    }

    #[test]
    fn test_projected_gaussian_invalid() {
        let pg = ProjectedGaussian::invalid();
        assert!(!pg.is_valid());
        assert_eq!(pg.depth, f32::MAX);
        assert_eq!(pg.opacity, 0.0);
    }

    #[test]
    fn test_gaussian_cloud_new() {
        let cloud = GaussianCloud::new();
        assert_eq!(cloud.num_gaussians(), 0);
        assert_eq!(cloud.num_active(), 0);
    }

    #[test]
    fn test_gaussian_cloud_push() {
        let mut cloud = GaussianCloud::new();
        let gaussian = Gaussian::new(
            Point3::new(1.0, 2.0, 3.0),
            Vector3::new(0.1, 0.1, 0.1),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.5, 0.5, 0.5),
        );

        let idx = cloud.push(gaussian);
        assert_eq!(idx, 0);
        assert_eq!(cloud.num_gaussians(), 1);
        assert_eq!(cloud.num_active(), 1);
    }

    #[test]
    fn test_gaussian_cloud_remove() {
        let mut cloud = GaussianCloud::new();

        let g1 = Gaussian::new(
            Point3::new(1.0, 0.0, 0.0),
            Vector3::new(0.1, 0.1, 0.1),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.5, 0.5, 0.5),
        );
        let g2 = Gaussian::new(
            Point3::new(2.0, 0.0, 0.0),
            Vector3::new(0.1, 0.1, 0.1),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.5, 0.5, 0.5),
        );

        cloud.push(g1);
        cloud.push(g2);
        assert_eq!(cloud.num_gaussians(), 2);

        cloud.remove(0);
        assert_eq!(cloud.num_gaussians(), 1);
    }

    #[test]
    fn test_gaussian_cloud_remove_updates_active_indices() {
        let mut cloud = GaussianCloud::new();
        for i in 0..3 {
            cloud.push(Gaussian::new(
                Point3::new(i as f32, 0.0, 0.0),
                Vector3::new(0.1, 0.1, 0.1),
                Vector4::new(0.0, 0.0, 0.0, 1.0),
                Vector3::new(0.5, 0.5, 0.5),
            ));
        }
        assert_eq!(cloud.active_indices, vec![0, 1, 2]);

        // Removing index 0 swaps the last element into its slot; the active
        // set must register the moved gaussian's new index (not an
        // out-of-range one).
        cloud.remove(0);
        assert_eq!(cloud.num_gaussians(), 2);
        let mut active = cloud.active_indices.clone();
        active.sort_unstable();
        assert_eq!(active, vec![0, 1]);
        assert!(
            cloud
                .active_indices
                .iter()
                .all(|&i| i < cloud.num_gaussians())
        );

        // Removing the final index must not disturb the remaining entry.
        cloud.remove(1);
        assert_eq!(cloud.num_gaussians(), 1);
        assert_eq!(cloud.active_indices, vec![0]);
    }

    #[test]
    fn test_gaussian_cloud_filter_by_opacity() {
        let mut cloud = GaussianCloud::new();

        let g1 = Gaussian::new(
            Point3::new(1.0, 0.0, 0.0),
            Vector3::new(0.1, 0.1, 0.1),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.5, 0.5, 0.5),
        )
        .with_opacity(0.1);

        let g2 = Gaussian::new(
            Point3::new(2.0, 0.0, 0.0),
            Vector3::new(0.1, 0.1, 0.1),
            Vector4::new(0.0, 0.0, 0.0, 1.0),
            Vector3::new(0.5, 0.5, 0.5),
        )
        .with_opacity(0.9);

        cloud.push(g1);
        cloud.push(g2);

        cloud.filter_by_opacity(0.5);
        assert_eq!(cloud.num_gaussians(), 1);
    }
}
