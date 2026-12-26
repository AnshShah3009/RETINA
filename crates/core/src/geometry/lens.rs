//! The lens models behind one interface, and the 14-coefficient model.

use super::distortion::{Distortion, FisheyeDistortion, invert_distortion};

/// A lens distortion model on normalised image coordinates.
///
/// The projection, undistortion, pose and calibration functions of
/// `cv-calib3d` take any of these. RETINA has [`Distortion`] (five
/// coefficients), [`ExtendedDistortion`] (fourteen) and [`FisheyeDistortion`]
/// (four).
///
/// # Example
/// ```
/// use cv_core::{Distortion, FisheyeDistortion, LensModel};
///
/// fn round_trip<L: LensModel>(lens: &L) -> f64 {
///     let (xd, yd) = lens.distort(0.3, -0.2);
///     let (x, y) = lens.undistort(xd, yd).unwrap();
///     (x - 0.3).hypot(y + 0.2)
/// }
/// assert!(round_trip(&Distortion::new(-0.2, 0.05, 1e-3, -1e-3, 0.0)) < 1e-12);
/// assert!(round_trip(&FisheyeDistortion::new(0.05, -0.01, 0.0, 0.0)) < 1e-12);
/// ```
pub trait LensModel: Copy + Send + Sync + std::fmt::Debug {
    /// The coefficients as an array, in OpenCV's order.
    type Coefficients: AsRef<[f64]> + AsMut<[f64]> + Copy + Default + Send + Sync;

    /// The coefficients, in OpenCV's order.
    fn coefficients(&self) -> Self::Coefficients;

    /// The model with these coefficients.
    fn from_coefficients(coefficients: Self::Coefficients) -> Self;

    /// Where the lens puts the ideal point `(x, y)`.
    fn distort(&self, x: f64, y: f64) -> (f64, f64);

    /// Derivative of [`distort`](Self::distort) by the point:
    /// `[[dxd/dx, dxd/dy], [dyd/dx, dyd/dy]]`.
    fn point_jacobian(&self, x: f64, y: f64) -> [[f64; 2]; 2];

    /// Derivative of [`distort`](Self::distort) by the coefficients.
    /// `out[i]` becomes `[dxd/dk_i, dyd/dk_i]`.
    ///
    /// # Panics
    /// If `out` is shorter than the number of coefficients.
    fn coefficient_jacobian(&self, x: f64, y: f64, out: &mut [[f64; 2]]);

    /// The ideal point that the lens puts at `(x, y)`, or `None` when the
    /// model has no inverse there.
    fn undistort(&self, x: f64, y: f64) -> Option<(f64, f64)>;

    /// Whether the radial part of the model turns back, or has a pole, at a
    /// point up to `radius` from the axis. No real lens does, and the model
    /// has no inverse beyond that point.
    ///
    /// ```
    /// use cv_core::{Distortion, LensModel};
    ///
    /// // r (1 - r^2 / 2) grows up to r = sqrt(2 / 3) = 0.816.
    /// let barrel = Distortion::new(-0.5, 0.0, 0.0, 0.0, 0.0);
    /// assert!(!barrel.folds_within(0.81));
    /// assert!(barrel.folds_within(0.82));
    /// ```
    fn folds_within(&self, radius: f64) -> bool {
        !self.rises_within(radius, 0.0)
    }

    /// Whether the radial part of the model has no pole and rises by more than
    /// `slope` times the distance from the axis, everywhere up to `radius`.
    /// The inverse stretches by less than `1 / slope` there. For a fisheye
    /// lens, distances are angles.
    ///
    /// ```
    /// use cv_core::{Distortion, LensModel};
    ///
    /// // The slope of r (1 - r^2 / 2) is 0.625 at r = 0.5.
    /// let barrel = Distortion::new(-0.5, 0.0, 0.0, 0.0, 0.0);
    /// assert!(barrel.rises_within(0.5, 0.62));
    /// assert!(!barrel.rises_within(0.5, 0.63));
    /// ```
    fn rises_within(&self, radius: f64, slope: f64) -> bool;

    /// The same lens as the five-coefficient model, when that is exact.
    fn as_brown_conrady(&self) -> Option<Distortion> {
        None
    }
}

impl LensModel for Distortion {
    type Coefficients = [f64; 5];

    fn coefficients(&self) -> [f64; 5] {
        [self.k1, self.k2, self.p1, self.p2, self.k3]
    }

    fn from_coefficients([k1, k2, p1, p2, k3]: [f64; 5]) -> Self {
        Self::new(k1, k2, p1, p2, k3)
    }

    #[inline]
    fn distort(&self, x: f64, y: f64) -> (f64, f64) {
        self.apply(x, y)
    }

    #[inline]
    fn point_jacobian(&self, x: f64, y: f64) -> [[f64; 2]; 2] {
        let (j11, j12, j22) = self.jacobian(x, y);
        [[j11, j12], [j12, j22]]
    }

    #[inline]
    fn coefficient_jacobian(&self, x: f64, y: f64, out: &mut [[f64; 2]]) {
        let r2 = x * x + y * y;
        let xy2 = 2.0 * x * y;
        out[..5].copy_from_slice(&[
            [x * r2, y * r2],
            [x * r2 * r2, y * r2 * r2],
            [xy2, r2 + 2.0 * y * y],
            [r2 + 2.0 * x * x, xy2],
            [x * r2 * r2 * r2, y * r2 * r2 * r2],
        ]);
    }

    fn undistort(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        self.remove_checked(x, y)
    }

    fn rises_within(&self, radius: f64, slope: f64) -> bool {
        let rise = [1.0 - slope, 3.0 * self.k1, 5.0 * self.k2, 7.0 * self.k3];
        is_positive(rise, radius * radius)
    }

    fn as_brown_conrady(&self) -> Option<Distortion> {
        Some(*self)
    }
}

impl LensModel for FisheyeDistortion {
    type Coefficients = [f64; 4];

    fn coefficients(&self) -> [f64; 4] {
        [self.k1, self.k2, self.k3, self.k4]
    }

    fn from_coefficients([k1, k2, k3, k4]: [f64; 4]) -> Self {
        Self::new(k1, k2, k3, k4)
    }

    #[inline]
    fn distort(&self, x: f64, y: f64) -> (f64, f64) {
        self.apply(x, y)
    }

    fn point_jacobian(&self, x: f64, y: f64) -> [[f64; 2]; 2] {
        let r2 = x * x + y * y;
        let r = r2.sqrt();
        // `apply` is the identity below this radius.
        if r < 1e-10 {
            return [[1.0, 0.0], [0.0, 1.0]];
        }
        let (theta_d, slope) = self.angle(r.atan());
        let scale = theta_d / r;
        // d(scale)/dr over r, so that d(scale)/dx = g * x.
        let g = (slope / (1.0 + r2) - scale) / r2;
        [
            [scale + g * x * x, g * x * y],
            [g * x * y, scale + g * y * y],
        ]
    }

    fn coefficient_jacobian(&self, x: f64, y: f64, out: &mut [[f64; 2]]) {
        let r = (x * x + y * y).sqrt();
        if r < 1e-10 {
            out[..4].fill([0.0; 2]);
            return;
        }
        let theta = r.atan();
        let theta2 = theta * theta;
        let mut power = theta / r;
        for d in &mut out[..4] {
            power *= theta2;
            *d = [x * power, y * power];
        }
    }

    /// `None` outside the field of view the polynomial covers, up to 90
    /// degrees from the axis.
    fn undistort(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let r_d = x.hypot(y);
        if !r_d.is_finite() {
            return None;
        }
        if r_d < 1e-10 {
            return Some((x, y));
        }
        // The angle grows with the radius up to the first turning point of
        // the polynomial. Bracket the root there, then Newton inside it.
        const STEPS: usize = 64;
        let limit = std::f64::consts::FRAC_PI_2;
        let mut lo = 0.0;
        let mut hi = None;
        for i in 1..=STEPS {
            let theta = limit * i as f64 / STEPS as f64;
            let (value, slope) = self.angle(theta);
            if value >= r_d {
                hi = Some(theta);
                break;
            }
            if slope <= 0.0 || !value.is_finite() {
                return None;
            }
            lo = theta;
        }
        let mut hi = hi?;
        let mut theta = 0.5 * (lo + hi);
        for _ in 0..100 {
            let (value, slope) = self.angle(theta);
            let f = value - r_d;
            if f > 0.0 {
                hi = theta;
            } else {
                lo = theta;
            }
            let newton = theta - f / slope;
            let next = if newton > lo && newton < hi {
                newton
            } else {
                0.5 * (lo + hi)
            };
            if (next - theta).abs() <= f64::EPSILON * theta {
                theta = next;
                break;
            }
            theta = next;
        }
        let r = theta.tan();
        if (self.angle(theta).0 - r_d).abs() > 1e-12 * r_d.max(1.0) || !r.is_finite() || r <= 0.0 {
            return None;
        }
        Some((x * (r / r_d), y * (r / r_d)))
    }

    fn rises_within(&self, radius: f64, slope: f64) -> bool {
        let [k1, k2, k3, k4] = self.coefficients();
        let rise = [1.0 - slope, 3.0 * k1, 5.0 * k2, 7.0 * k3, 9.0 * k4];
        is_positive(rise, radius.atan().powi(2))
    }
}

impl FisheyeDistortion {
    /// The distorted angle for `theta`, and its derivative.
    #[inline]
    fn angle(&self, theta: f64) -> (f64, f64) {
        let t2 = theta * theta;
        let value = theta * (1.0 + t2 * (self.k1 + t2 * (self.k2 + t2 * (self.k3 + t2 * self.k4))));
        let slope = 1.0
            + t2 * (3.0 * self.k1
                + t2 * (5.0 * self.k2 + t2 * (7.0 * self.k3 + t2 * 9.0 * self.k4)));
        (value, slope)
    }
}

type Matrix = [[f64; 3]; 3];

/// Rational radial, tangential, thin-prism and tilted-sensor distortion: all
/// fourteen coefficients of `cv::calibrateCamera`.
///
/// With `r2 = x^2 + y^2` and
/// `q = (1 + k1 r2 + k2 r2^2 + k3 r2^3) / (1 + k4 r2 + k5 r2^2 + k6 r2^3)`:
///
/// ```text
/// x' = x q + 2 p1 x y + p2 (r2 + 2 x^2) + s1 r2 + s2 r2^2
/// y' = y q + p1 (r2 + 2 y^2) + 2 p2 x y + s3 r2 + s4 r2^2
/// ```
///
/// after which the sensor's tilt by `tau_x` and `tau_y` maps `(x', y')` through
/// a homography.
///
/// # Example
/// ```
/// use cv_core::{ExtendedDistortion, LensModel};
///
/// // The eight coefficients of the rational model, in OpenCV's order.
/// let lens =
///     ExtendedDistortion::from_slice(&[0.9, 0.3, 1e-3, -1e-3, 0.02, 1.2, 0.5, 0.08]).unwrap();
/// let (xd, yd) = lens.distort(0.4, 0.3);
/// let (x, y) = lens.undistort(xd, yd).unwrap();
/// assert!((x - 0.4).abs() < 1e-12 && (y - 0.3).abs() < 1e-12);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtendedDistortion {
    /// k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tau_x, tau_y.
    c: [f64; 14],
    /// The homography of the tilt, kept because it needs trigonometry.
    tilt: Option<Matrix>,
}

impl ExtendedDistortion {
    /// The model without distortion.
    pub fn none() -> Self {
        Self::from_coefficients([0.0; 14])
    }

    /// The model from OpenCV's `distCoeffs`,
    /// `k1, k2, p1, p2[, k3[, k4, k5, k6[, s1, s2, s3, s4[, tau_x, tau_y]]]]`.
    ///
    /// # Errors
    /// [`Error::InvalidInput`](crate::Error::InvalidInput) unless there are 0,
    /// 4, 5, 8, 12 or 14 finite coefficients.
    pub fn from_slice(coefficients: &[f64]) -> crate::Result<Self> {
        if !matches!(coefficients.len(), 0 | 4 | 5 | 8 | 12 | 14) {
            return Err(crate::Error::InvalidInput(format!(
                "expected 0, 4, 5, 8, 12 or 14 distortion coefficients, got {}",
                coefficients.len()
            )));
        }
        if coefficients.iter().any(|v| !v.is_finite()) {
            return Err(crate::Error::InvalidInput(
                "distortion coefficients must be finite".into(),
            ));
        }
        let mut c = [0.0; 14];
        c[..coefficients.len()].copy_from_slice(coefficients);
        Ok(Self::from_coefficients(c))
    }

    /// The part before the tilt.
    #[inline]
    fn flat(&self, x: f64, y: f64) -> (f64, f64) {
        let [k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, ..] = self.c;
        let r2 = x * x + y * y;
        let q = (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1.0 + r2 * (k4 + r2 * (k5 + r2 * k6)));
        let xy2 = 2.0 * x * y;
        (
            x * q + p1 * xy2 + p2 * (r2 + 2.0 * x * x) + r2 * (s1 + s2 * r2),
            y * q + p1 * (r2 + 2.0 * y * y) + p2 * xy2 + r2 * (s3 + s4 * r2),
        )
    }

    /// Derivative of [`flat`](Self::flat) by the point.
    #[inline]
    fn flat_jacobian(&self, x: f64, y: f64) -> [[f64; 2]; 2] {
        let [k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, ..] = self.c;
        let r2 = x * x + y * y;
        let below = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6));
        let q = (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))) / below;
        // Twice dq/d(r2), so that dq/dx = g x.
        let g = 2.0
            * (k1 + r2 * (2.0 * k2 + r2 * 3.0 * k3) - q * (k4 + r2 * (2.0 * k5 + r2 * 3.0 * k6)))
            / below;
        // Twice the derivative of the thin-prism terms by r2.
        let (gx, gy) = (2.0 * s1 + 4.0 * s2 * r2, 2.0 * s3 + 4.0 * s4 * r2);
        let cross = g * x * y + 2.0 * p1 * x + 2.0 * p2 * y;
        [
            [
                q + g * x * x + 2.0 * p1 * y + 6.0 * p2 * x + gx * x,
                cross + gx * y,
            ],
            [
                cross + gy * x,
                q + g * y * y + 6.0 * p1 * y + 2.0 * p2 * x + gy * y,
            ],
        ]
    }
}

impl Default for ExtendedDistortion {
    fn default() -> Self {
        Self::none()
    }
}

impl From<Distortion> for ExtendedDistortion {
    fn from(d: Distortion) -> Self {
        let mut c = [0.0; 14];
        c[..5].copy_from_slice(&d.coefficients());
        Self::from_coefficients(c)
    }
}

impl LensModel for ExtendedDistortion {
    type Coefficients = [f64; 14];

    fn coefficients(&self) -> [f64; 14] {
        self.c
    }

    fn from_coefficients(c: [f64; 14]) -> Self {
        Self {
            c,
            tilt: (c[12] != 0.0 || c[13] != 0.0).then(|| tilt_matrix(c[12], c[13])),
        }
    }

    #[inline]
    fn distort(&self, x: f64, y: f64) -> (f64, f64) {
        let (x, y) = self.flat(x, y);
        match &self.tilt {
            None => (x, y),
            Some(m) => through(m, x, y),
        }
    }

    #[inline]
    fn point_jacobian(&self, x: f64, y: f64) -> [[f64; 2]; 2] {
        let flat = self.flat_jacobian(x, y);
        match &self.tilt {
            None => flat,
            Some(m) => {
                let (x, y) = self.flat(x, y);
                let t = through_jacobian(m, x, y);
                std::array::from_fn(|i| {
                    std::array::from_fn(|j| t[i][0] * flat[0][j] + t[i][1] * flat[1][j])
                })
            }
        }
    }

    fn coefficient_jacobian(&self, x: f64, y: f64, out: &mut [[f64; 2]]) {
        let [k1, k2, _, _, k3, k4, k5, k6, ..] = self.c;
        let r2 = x * x + y * y;
        let (r4, r6) = (r2 * r2, r2 * r2 * r2);
        let below = 1.0 / (1.0 + k4 * r2 + k5 * r4 + k6 * r6);
        let q = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) * below;
        let xy2 = 2.0 * x * y;
        let radial = |v: f64| [x * v, y * v];
        out[..12].copy_from_slice(&[
            radial(r2 * below),
            radial(r4 * below),
            [xy2, r2 + 2.0 * y * y],
            [r2 + 2.0 * x * x, xy2],
            radial(r6 * below),
            radial(-r2 * q * below),
            radial(-r4 * q * below),
            radial(-r6 * q * below),
            [r2, 0.0],
            [r4, 0.0],
            [0.0, r2],
            [0.0, r4],
        ]);
        let (x, y) = self.flat(x, y);
        if let Some(m) = &self.tilt {
            let t = through_jacobian(m, x, y);
            for d in &mut out[..12] {
                let [dx, dy] = *d;
                *d = [t[0][0] * dx + t[0][1] * dy, t[1][0] * dx + t[1][1] * dy];
            }
        }
        let m = self.tilt.unwrap_or(IDENTITY);
        let derivatives = tilt_derivatives(self.c[12], self.c[13]);
        let (xd, yd) = through(&m, x, y);
        let w = m[2][0] * x + m[2][1] * y + m[2][2];
        for (d, out) in derivatives.iter().zip(&mut out[12..14]) {
            let [du, dv, dw] = [0, 1, 2].map(|i| d[i][0] * x + d[i][1] * y + d[i][2]);
            *out = [(du - xd * dw) / w, (dv - yd * dw) / w];
        }
    }

    fn undistort(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let (x, y) = match &self.tilt {
            None => (x, y),
            Some(m) => through(&inverse(m)?, x, y),
        };
        if self.c[..12].iter().all(|&v| v == 0.0) {
            return (x.is_finite() && y.is_finite()).then_some((x, y));
        }
        let [k1, k2, _, _, k3, k4, k5, k6, ..] = self.c;
        invert_distortion(
            x,
            y,
            |r| {
                let r2 = r * r;
                let below = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6));
                // Beyond a pole of the rational function there is no lens.
                if below <= 0.0 {
                    return f64::NAN;
                }
                r * (1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))) / below
            },
            |x, y| self.flat(x, y),
            |x, y| self.flat_jacobian(x, y),
        )
    }

    fn rises_within(&self, radius: f64, slope: f64) -> bool {
        let [k1, k2, _, _, k3, k4, k5, k6, ..] = self.c;
        let above = [1.0, k1, k2, k3];
        let below = [1.0, k4, k5, k6];
        // What the slope of r above / below exceeds `slope` by, times below^2,
        // by the powers of r^2.
        let mut rise = [0.0; 7];
        for (i, a) in above.iter().enumerate() {
            for (j, b) in below.iter().enumerate() {
                rise[i + j] += ((1.0 + 2.0 * (i as f64 - j as f64)) * a - slope * below[i]) * b;
            }
        }
        let end = radius * radius;
        is_positive(below, end) && is_positive(rise, end)
    }

    fn as_brown_conrady(&self) -> Option<Distortion> {
        let [k1, k2, p1, p2, k3, rest @ ..] = self.c;
        rest.iter()
            .all(|&v| v == 0.0)
            .then(|| Distortion::new(k1, k2, p1, p2, k3))
    }
}

/// Whether the polynomial `c[0] + c[1] s + ...` is positive on all of
/// `[0, end]`, where `end` may be infinite.
fn is_positive<const N: usize>(mut c: [f64; N], end: f64) -> bool {
    if end.is_nan() || !c.iter().all(|v| v.is_finite()) {
        return false;
    }
    if end <= 1.0 {
        let mut power = 1.0;
        for c in &mut c {
            *c *= power;
            power *= end;
        }
        return is_positive_bernstein(bernstein(c), 50);
    }
    // Beyond one, over a power of s: a polynomial in 1 / s on [1 / end, 1].
    // Without its zeros at the front it has the sign of `c` at infinity too.
    let mut beyond = c;
    beyond.reverse();
    let zeros = beyond.iter().take_while(|&&v| v == 0.0).count();
    beyond.rotate_left(zeros % N);
    let (_, beyond) = split(bernstein(beyond), 1.0 / end);
    is_positive_bernstein(bernstein(c), 50) && is_positive_bernstein(beyond, 50)
}

/// The Bernstein coefficients on `[0, 1]` of `c[0] + c[1] s + ...`.
fn bernstein<const N: usize>(c: [f64; N]) -> [f64; N] {
    // Entry j is the sum over i <= j of binomial(j, i) / binomial(N - 1, i) c[i].
    std::array::from_fn(|j| {
        let mut weight = 1.0;
        let mut sum = 0.0;
        for (i, c) in c.iter().enumerate().take(j + 1) {
            sum += weight * c;
            weight *= (j - i) as f64 / (N - 1 - i).max(1) as f64;
        }
        sum
    })
}

/// The coefficients on both parts of an interval cut at this fraction of it.
fn split<const N: usize>(mut b: [f64; N], at: f64) -> ([f64; N], [f64; N]) {
    let mut left = b;
    for (i, left) in left.iter_mut().enumerate().skip(1) {
        for j in 0..N - i {
            b[j] = (1.0 - at) * b[j] + at * b[j + 1];
        }
        *left = b[0];
    }
    (left, b)
}

/// A polynomial lies between its smallest and its largest Bernstein
/// coefficient, so halving the interval until they agree on the sign finds even
/// the narrowest dip.
fn is_positive_bernstein<const N: usize>(b: [f64; N], halvings: usize) -> bool {
    if b.iter().all(|&v| v > 0.0) {
        return true;
    }
    // The first and the last coefficient are values of the polynomial.
    if !(b[0] > 0.0 && b[N - 1] > 0.0) || halvings == 0 {
        return false;
    }
    let (left, right) = split(b, 0.5);
    is_positive_bernstein(left, halvings - 1) && is_positive_bernstein(right, halvings - 1)
}

const IDENTITY: Matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn sum(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] + b[i][j]))
}

/// The point `(x, y)` mapped by the homography `m`.
#[inline]
fn through(m: &Matrix, x: f64, y: f64) -> (f64, f64) {
    let [u, v, w] = [0, 1, 2].map(|i| m[i][0] * x + m[i][1] * y + m[i][2]);
    (u / w, v / w)
}

fn through_jacobian(m: &Matrix, x: f64, y: f64) -> [[f64; 2]; 2] {
    let w = m[2][0] * x + m[2][1] * y + m[2][2];
    let (u, v) = through(m, x, y);
    [
        [(m[0][0] - u * m[2][0]) / w, (m[0][1] - u * m[2][1]) / w],
        [(m[1][0] - v * m[2][0]) / w, (m[1][1] - v * m[2][1]) / w],
    ]
}

fn inverse(m: &Matrix) -> Option<Matrix> {
    let m = nalgebra::Matrix3::from_fn(|i, j| m[i][j]).try_inverse()?;
    Some(std::array::from_fn(|i| std::array::from_fn(|j| m[(i, j)])))
}

/// The rotation of the tilted sensor, and its derivatives by the two angles.
fn tilt_rotation(tau_x: f64, tau_y: f64) -> (Matrix, [Matrix; 2]) {
    let (sx, cx) = tau_x.sin_cos();
    let (sy, cy) = tau_y.sin_cos();
    let x = [[1.0, 0.0, 0.0], [0.0, cx, sx], [0.0, -sx, cx]];
    let y = [[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]];
    let dx = [[0.0, 0.0, 0.0], [0.0, -sx, cx], [0.0, -cx, -sx]];
    let dy = [[-sy, 0.0, -cy], [0.0, 0.0, 0.0], [cy, 0.0, -sy]];
    (product(&y, &x), [product(&y, &dx), product(&dy, &x)])
}

/// The projection onto the tilted sensor that `r` belongs to.
fn tilt_projection(r: &Matrix, corner: f64) -> Matrix {
    [
        [r[2][2], 0.0, -r[0][2]],
        [0.0, r[2][2], -r[1][2]],
        [0.0, 0.0, corner],
    ]
}

/// The homography of a tilted sensor, as in OpenCV's
/// `modules/calib/src/distortion_model.hpp` (Apache-2.0).
fn tilt_matrix(tau_x: f64, tau_y: f64) -> Matrix {
    let (r, _) = tilt_rotation(tau_x, tau_y);
    product(&tilt_projection(&r, 1.0), &r)
}

fn tilt_derivatives(tau_x: f64, tau_y: f64) -> [Matrix; 2] {
    let (r, dr) = tilt_rotation(tau_x, tau_y);
    dr.map(|dr| {
        sum(
            &product(&tilt_projection(&dr, 0.0), &r),
            &product(&tilt_projection(&r, 1.0), &dr),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: [f64; 14] = [
        0.9, 0.3, 1e-3, -2e-3, 0.02, 1.2, 0.5, 0.08, 2e-3, -1e-3, -3e-3, 5e-4, 0.03, -0.05,
    ];
    const POINTS: [(f64, f64); 6] = [
        (0.0, 0.0),
        (1e-7, -2e-7),
        (0.31, -0.17),
        (-0.62, 0.48),
        (0.9, 0.7),
        (-1.1, -0.05),
    ];

    /// Both Jacobians against central differences.
    fn check_jacobians<L: LensModel>(lens: L) {
        let h = 1e-6;
        let slope =
            |a: (f64, f64), b: (f64, f64)| [(a.0 - b.0) / (2.0 * h), (a.1 - b.1) / (2.0 * h)];
        for (x, y) in POINTS {
            let j = lens.point_jacobian(x, y);
            let dx = slope(lens.distort(x + h, y), lens.distort(x - h, y));
            let dy = slope(lens.distort(x, y + h), lens.distort(x, y - h));
            for i in 0..2 {
                assert!((j[i][0] - dx[i]).abs() < 1e-8, "{lens:?} at ({x}, {y})");
                assert!((j[i][1] - dy[i]).abs() < 1e-8, "{lens:?} at ({x}, {y})");
            }
            let c = lens.coefficients();
            let mut out = [[f64::NAN; 2]; 14];
            lens.coefficient_jacobian(x, y, &mut out);
            for k in 0..c.as_ref().len() {
                let at = |step: f64| {
                    let mut c = c;
                    c.as_mut()[k] += step;
                    L::from_coefficients(c).distort(x, y)
                };
                let d = slope(at(h), at(-h));
                for i in 0..2 {
                    assert!(
                        (out[k][i] - d[i]).abs() < 1e-8,
                        "{lens:?} at ({x}, {y}), coefficient {k}: {} and {}",
                        out[k][i],
                        d[i]
                    );
                }
            }
        }
    }

    #[test]
    fn jacobians_match_central_differences() {
        check_jacobians(Distortion::new(-0.2, 0.05, 1e-3, -2e-3, 0.01));
        check_jacobians(FisheyeDistortion::new(0.05, -0.02, 0.01, -3e-3));
        check_jacobians(ExtendedDistortion::from_slice(&FULL).unwrap());
        check_jacobians(ExtendedDistortion::from_slice(&FULL[..12]).unwrap());
        check_jacobians(ExtendedDistortion::none());
    }

    #[test]
    fn undistort_inverts_distort() {
        fn check<L: LensModel>(lens: L) {
            for (x, y) in POINTS {
                let (xd, yd) = lens.distort(x, y);
                let (u, v) = lens
                    .undistort(xd, yd)
                    .unwrap_or_else(|| panic!("{lens:?} at ({x}, {y})"));
                assert!(
                    (u - x).hypot(v - y) < 1e-11,
                    "{lens:?} at ({x}, {y}): ({u}, {v})"
                );
            }
        }
        check(FisheyeDistortion::new(0.05, -0.02, 0.01, -3e-3));
        for n in [4, 5, 8, 12, 14] {
            check(ExtendedDistortion::from_slice(&FULL[..n]).unwrap());
        }
        check(
            ExtendedDistortion::from_slice(&[
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.2,
            ])
            .unwrap(),
        );
    }

    #[test]
    fn a_point_without_an_inverse_is_none() {
        // theta (1 - theta^2) never exceeds 0.385.
        let fisheye = FisheyeDistortion::new(-1.0, 0.0, 0.0, 0.0);
        assert_eq!(fisheye.undistort(0.5, 0.0), None);
        assert!(fisheye.undistort(0.38, 0.0).is_some());
        // An ideal fisheye puts 90 degrees at pi / 2.
        assert_eq!(FisheyeDistortion::none().undistort(1.6, 0.0), None);
        // r (1 - r^2 / 2) never exceeds 0.545.
        let barrel = ExtendedDistortion::from_slice(&[-0.5, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(barrel.undistort(0.6, 0.0), None);
        for bad in [f64::NAN, f64::INFINITY] {
            assert_eq!(barrel.undistort(bad, 0.0), None);
            assert_eq!(ExtendedDistortion::none().undistort(0.0, bad), None);
            assert_eq!(fisheye.undistort(bad, 0.0), None);
        }
    }

    /// Against the slope at many radii, for lenses of every kind of turn.
    #[test]
    fn folds_are_where_the_slope_changes_sign() {
        fn first_fold<L: LensModel>(lens: L) -> Option<f64> {
            (1..=20_000).map(|i| f64::from(i) * 1e-4).find(|&r| {
                let [[along, _], _] = lens.point_jacobian(r, 0.0);
                along <= 0.0 || lens.distort(r, 0.0).0 <= 0.0
            })
        }
        fn check<L: LensModel>(lens: L) -> bool {
            match first_fold(lens) {
                Some(r) => {
                    assert!(!lens.folds_within(r - 2e-4), "{lens:?} before {r}");
                    assert!(lens.folds_within(r), "{lens:?} at {r}");
                    true
                }
                None => {
                    assert!(!lens.folds_within(2.0), "{lens:?}");
                    false
                }
            }
        }
        let mut seed = 1u64;
        let mut random = |scale: f64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            scale * ((seed >> 33) as f64 / f64::from(1u32 << 30) - 1.0)
        };
        let mut folded = 0;
        for _ in 0..300 {
            let k = [0.4, 0.2, 0.1, 0.4, 0.2, 0.1].map(&mut random);
            folded += usize::from(check(Distortion::new(k[0], k[1], 0.0, 0.0, k[2])));
            folded += usize::from(check(FisheyeDistortion::new(k[0], k[1], k[2], k[5])));
            let radial = [k[0], k[1], 0.0, 0.0, k[2], k[3], k[4], k[5]];
            folded += usize::from(check(ExtendedDistortion::from_slice(&radial).unwrap()));
        }
        assert!((200..700).contains(&folded), "{folded} of 900");
    }

    /// Two poles that a zero between them all but hides: what
    /// `cv2.calibrateCamera` 5.1.0 makes of the left photos in OpenCV's
    /// samples with `CALIB_RATIONAL_MODEL`.
    #[test]
    fn a_narrow_pole_is_a_fold() {
        let lens = |k5| {
            let c = [-24.1973, 147.1361, 0.0, 0.0, -9.1413, -23.9233, k5, 30.8139];
            let mut full = [0.0; 14];
            full[..8].copy_from_slice(&c);
            ExtendedDistortion::from_coefficients(full)
        };
        let photos = lens(140.5178);
        assert!(photos.folds_within(0.4) && !photos.folds_within(0.25));
        let r2: f64 = 0.0834;
        let below = |k5: f64| 1.0 + r2 * (-23.9233 + r2 * (k5 + r2 * 30.8139));
        assert!(below(140.5178).abs() < 1e-3);
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(lens(bad).folds_within(1.0));
        }
    }

    #[test]
    fn the_rise_is_the_smallest_slope() {
        fn check<L: LensModel>(lens: L, radius: f64, slope: impl Fn(f64) -> f64) {
            let least = (0..=100_000)
                .map(|i| slope(radius * f64::from(i) * 1e-5))
                .fold(f64::INFINITY, f64::min);
            assert!(least > 0.1 && least < 0.95, "{least}");
            assert!(lens.rises_within(radius, least - 1e-6), "{lens:?} {least}");
            assert!(!lens.rises_within(radius, least + 1e-6), "{lens:?} {least}");
        }
        let along = |lens: ExtendedDistortion| move |r| lens.point_jacobian(r, 0.0)[0][0];
        for c in [
            &[-0.3, 0.3, 0.0, 0.0, 0.0][..],
            &[0.9, 0.3, 0.0, 0.0, 0.02, 1.2, 0.5, 0.08],
            &[-1.0, 0.5, 0.0, 0.0, 0.1, -0.7, 0.3, 0.2],
        ] {
            let lens = ExtendedDistortion::from_slice(c).unwrap();
            check(lens, 0.8, along(lens));
            if let Some(brown) = lens.as_brown_conrady() {
                check(brown, 0.8, along(lens));
            }
        }
        let fisheye = FisheyeDistortion::new(-0.2, 0.1, 0.0, 0.0);
        check(fisheye, 1.5, |r| fisheye.angle(r.atan()).1);
    }

    /// Radii where the powers overflow, or where a fold near the axis is a
    /// tiny part of the interval.
    #[test]
    fn folds_are_found_out_to_infinity() {
        let brown = |k1, k2, k3| Distortion::new(k1, k2, 0.0, 0.0, k3);
        let rational = |c: &[f64]| ExtendedDistortion::from_slice(c).unwrap();
        for radius in [1e3, 1e9, 1e60, f64::INFINITY] {
            assert!(!brown(0.0, 0.0, 0.0).folds_within(radius));
            assert!(!ExtendedDistortion::none().folds_within(radius));
            // 1 - 0.3 s + 0.5 s^2 has no root, 1 - 1.5 s + 0.5 s^2 has 1 and 2.
            assert!(!brown(-0.1, 0.1, 0.0).folds_within(radius));
            assert!(brown(-0.5, 0.1, 0.0).folds_within(radius));
            // r / (1 + s / 2) turns back at s = 2.
            let turns = rational(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]);
            assert!(turns.folds_within(radius) && !turns.folds_within(1.41));
            // r (1 + s) / (1 + s / 2) never does.
            let grows = rational(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]);
            assert!(!grows.folds_within(radius));
            assert!(!FisheyeDistortion::new(0.0, 0.0, 0.0, 0.0).folds_within(radius));
        }
        assert!(brown(-0.1, 0.1, 0.0).folds_within(f64::NAN));
        assert!(!brown(-0.5, 0.0, 0.0).folds_within(0.0));
    }

    #[test]
    fn five_coefficients_are_the_brown_conrady_model() {
        let brown = Distortion::new(-0.2, 0.05, 1e-3, -2e-3, 0.01);
        let extended = ExtendedDistortion::from(brown);
        for (x, y) in POINTS {
            let (a, b) = (brown.apply(x, y), extended.distort(x, y));
            assert!((a.0 - b.0).hypot(a.1 - b.1) < 1e-15);
        }
        assert_eq!(
            extended.as_brown_conrady().unwrap().coefficients(),
            brown.coefficients()
        );
        let full = ExtendedDistortion::from_slice(&FULL).unwrap();
        assert!(full.as_brown_conrady().is_none());
        assert_eq!(full.coefficients(), FULL);
    }

    #[test]
    fn a_wrong_number_of_coefficients_is_an_error() {
        for n in [1, 3, 6, 13] {
            assert!(ExtendedDistortion::from_slice(&FULL[..n]).is_err());
        }
        assert!(ExtendedDistortion::from_slice(&[f64::NAN, 0.0, 0.0, 0.0]).is_err());
        assert_eq!(
            ExtendedDistortion::from_slice(&[]).unwrap(),
            ExtendedDistortion::none()
        );
    }
}
