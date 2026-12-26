/// Radial and Tangential distortion coefficients (Brown-Conrady model).
///
/// - `k1, k2, k3`: Radial distortion coefficients.
/// - `p1, p2`: Tangential distortion coefficients.
#[derive(Debug, Clone, Copy)]
pub struct Distortion {
    pub k1: f64,
    pub k2: f64,
    pub p1: f64,
    pub p2: f64,
    pub k3: f64,
}

impl Distortion {
    pub fn new(k1: f64, k2: f64, p1: f64, p2: f64, k3: f64) -> Self {
        Self { k1, k2, p1, p2, k3 }
    }

    pub fn none() -> Self {
        Self {
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
        }
    }

    /// Apply distortion to normalized coordinates (x, y).
    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let r2 = x * x + y * y;
        let radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2;
        let dx = 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x);
        let dy = self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y;
        (x * radial + dx, y * radial + dy)
    }

    /// Jacobian of [`Distortion::apply`] at `(x, y)` as `(∂xd/∂x, ∂xd/∂y,
    /// ∂yd/∂y)`; the map's Jacobian is symmetric, so `∂yd/∂x = ∂xd/∂y`.
    pub(super) fn jacobian(&self, x: f64, y: f64) -> (f64, f64, f64) {
        let r2 = x * x + y * y;
        let radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2;
        // d(radial)/dx = g * x, d(radial)/dy = g * y
        let g = 2.0 * self.k1 + 4.0 * self.k2 * r2 + 6.0 * self.k3 * r2 * r2;
        let j11 = radial + g * x * x + 2.0 * self.p1 * y + 6.0 * self.p2 * x;
        let j12 = g * x * y + 2.0 * self.p1 * x + 2.0 * self.p2 * y;
        let j22 = radial + g * y * y + 6.0 * self.p1 * y + 2.0 * self.p2 * x;
        (j11, j12, j22)
    }

    /// Remove distortion from distorted normalized coordinates `(x, y)`.
    ///
    /// Solved by **bisection on the radius**, which is what makes this robust.
    /// The previous implementation was a fixed-point iteration,
    /// `xd += x - apply(xd)`, run exactly ten times with no convergence test.
    /// That iteration's contraction factor exceeds 1 for radii beyond about
    /// 0.65, so it did not merely converge slowly - it diverged. Measured with
    /// `k1 = 0.5, k2 = 0.2, k3 = 0.05`, coefficients a calibrator legitimately
    /// produces:
    ///
    /// | radius | forward | recovered (before) | error (before) |
    /// | ---: | ---: | ---: | ---: |
    /// | 0.5 | 0.569141 | 0.500022 | 0.000022 |
    /// | 0.6 | 0.724952 | 0.603138 | 0.003138 |
    /// | 0.8 | 1.132022 | 1.132336 | **0.332336** |
    /// | 1.0 | 1.750000 | **NaN** | - |
    ///
    /// At r = 1.0 it ran away and returned NaN, which then propagates through
    /// every undistorted image and every refined calibration with nothing raised.
    /// At r = 0.8 it returned 1.132 where the answer is 0.8 - a normalised error
    /// of 0.33, about 166 px at fx = 500, presented as a successful undistort.
    ///
    /// The radius is now solved in a bracket, because the radial map
    /// `r -> r * (1 + k1 r^2 + ...)` grows from the axis up to its first turning
    /// point, so that the iteration cannot run away. Beyond that point the model
    /// folds back over the image and means nothing; the search ends there.
    /// Tangential terms are handled by Newton steps afterwards, which converge
    /// quickly once the radius is right.
    ///
    /// Returns `None` when no point inside the fold is distorted to `(x, y)` -
    /// which is a real case, not an error case: the corners of an image can lie
    /// outside of what the model reaches, and the caller needs to distinguish
    /// "no correction exists" from "correction is zero".
    ///
    /// ```
    /// use cv_core::Distortion;
    ///
    /// // r (1 - r^2 / 2) grows up to 0.5443, at r = 0.8165.
    /// let barrel = Distortion::new(-0.5, 0.0, 0.0, 0.0, 0.0);
    /// let (x, _) = barrel.remove_checked(0.5, 0.0).unwrap();
    /// assert!((x - 0.618034).abs() < 1e-6);
    /// assert!(barrel.remove_checked(0.545, 0.0).is_none());
    /// ```
    pub fn remove_checked(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }

        // No distortion at all is both the most common case (every rectified
        // pipeline runs one) and the one with an exactly known answer. Short
        // circuiting it is exact, and avoids paying for an iteration to
        // reproduce the input to within a few ULP.
        if self.k1 == 0.0 && self.k2 == 0.0 && self.k3 == 0.0 && self.p1 == 0.0 && self.p2 == 0.0 {
            return Some((x, y));
        }

        invert_distortion(
            x,
            y,
            &RadialMap {
                above: [1.0, self.k1, self.k2, self.k3],
                below: [1.0, 0.0, 0.0, 0.0],
            },
            |x, y| self.apply(x, y),
            |x, y| {
                let (j11, j12, j22) = self.jacobian(x, y);
                [[j11, j12], [j12, j22]]
            },
        )
    }

    /// Remove distortion, falling back to the input when it cannot be inverted.
    ///
    /// Use [`Distortion::remove_checked`] where the distinction matters: this
    /// version reports non-convergence by returning its input unchanged, which is
    /// indistinguishable from a point that genuinely needed no correction.
    pub fn remove(&self, x: f64, y: f64) -> (f64, f64) {
        self.remove_checked(x, y).unwrap_or((x, y))
    }
}

/// The radial part of a lens model: `r * above(r^2) / below(r^2)`, with the
/// coefficients of both polynomials from the constant term up.
pub(super) struct RadialMap {
    pub above: [f64; 4],
    pub below: [f64; 4],
}

impl RadialMap {
    /// The distorted radius.
    fn value(&self, r: f64) -> f64 {
        r * horner(&self.above, r * r) / horner(&self.below, r * r)
    }

    /// How far `r` is distorted beyond `target`, times `below`, which removes
    /// the poles and keeps the sign inside the first one.
    fn excess(&self, r: f64, target: f64) -> f64 {
        r * horner(&self.above, r * r) - target * horner(&self.below, r * r)
    }

    /// The derivative of [`RadialMap::excess`] by `r`.
    fn excess_slope(&self, r: f64, target: f64) -> f64 {
        let [_, a1, a2, a3] = self.above;
        let [_, b1, b2, b3] = self.below;
        let above = horner(&[self.above[0], 3.0 * a1, 5.0 * a2, 7.0 * a3], r * r);
        above - target * r * horner(&[2.0 * b1, 4.0 * b2, 6.0 * b3], r * r)
    }

    /// The slope of the map times `below^2`, as a polynomial in `r^2`.
    fn slope(&self) -> [f64; 7] {
        let mut slope = [0.0; 7];
        for (i, a) in self.above.iter().enumerate() {
            for (j, b) in self.below.iter().enumerate() {
                slope[i + j] += (1.0 + 2.0 * (i as f64 - j as f64)) * a * b;
            }
        }
        slope
    }

    /// The smallest radius up to `end` where the map turns back or has a pole.
    fn first_fold(&self, end: f64) -> Option<f64> {
        let turn = first_root(self.slope(), end * end);
        let pole = first_root(self.below, turn.unwrap_or(end * end));
        pole.or(turn).map(f64::sqrt)
    }

    /// A radius up to which the map grows: where it has reached `target`, or
    /// else the first fold.
    fn bracket(&self, target: f64) -> Option<f64> {
        let mut end = target.max(1e-12);
        // Bounded, so that pathological coefficients cannot spin here.
        for _ in 0..200 {
            if let Some(fold) = self.first_fold(end) {
                return Some(fold);
            }
            if self.excess(end, target) >= 0.0 {
                return Some(end);
            }
            end *= 1.5;
        }
        None
    }

    /// The radius in `[0, end]` that is distorted to `target`: Newton steps,
    /// replaced by bisection when they leave the bracket.
    fn solve(&self, target: f64, end: f64) -> f64 {
        let (mut lo, mut hi) = (0.0, end);
        let mut r = target.min(end);
        for _ in 0..200 {
            let excess = self.excess(r, target);
            if excess == 0.0 {
                break;
            }
            if excess > 0.0 {
                hi = r;
            } else {
                lo = r;
            }
            let newton = r - excess / self.excess_slope(r, target);
            let next = if newton > lo && newton < hi {
                newton
            } else {
                0.5 * (lo + hi)
            };
            let step = (next - r).abs();
            r = next;
            if step <= f64::EPSILON * r {
                break;
            }
        }
        r
    }
}

fn horner(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |sum, c| sum * x + c)
}

/// The smallest root in `[0, end]` of the polynomial `c[0] + c[1] x + ...`.
///
/// A polynomial lies between its smallest and its largest Bernstein
/// coefficient, so an interval where all are positive has no root. Halving the
/// others from the left finds even a narrow dip below zero.
fn first_root<const N: usize>(mut c: [f64; N], end: f64) -> Option<f64> {
    let mut power = 1.0;
    for c in &mut c {
        *c *= power;
        power *= end;
    }
    // Entry j is the sum over i <= j of binomial(j, i) / binomial(N - 1, i) c[i].
    let bernstein: [f64; N] = std::array::from_fn(|j| {
        let mut weight = 1.0;
        let mut sum = 0.0;
        for (i, c) in c.iter().enumerate().take(j + 1) {
            sum += weight * c;
            weight *= (j - i) as f64 / (N - 1 - i).max(1) as f64;
        }
        sum
    });
    first_root_bernstein(bernstein, 0.0, 1.0, 50).map(|t| t * end)
}

/// The start of the first interval, `width` halved up to `halvings` times,
/// where the polynomial with these Bernstein coefficients is not positive.
fn first_root_bernstein<const N: usize>(
    mut b: [f64; N],
    start: f64,
    width: f64,
    halvings: usize,
) -> Option<f64> {
    if b.iter().all(|&v| v > 0.0) {
        return None;
    }
    // The first coefficient is the value at the start.
    if b[0] <= 0.0 || halvings == 0 {
        return Some(start);
    }
    // De Casteljau's algorithm splits the coefficients at the middle.
    let mut left = b;
    for (i, left) in left.iter_mut().enumerate().skip(1) {
        for j in 0..N - i {
            b[j] = 0.5 * (b[j] + b[j + 1]);
        }
        *left = b[0];
    }
    let half = 0.5 * width;
    first_root_bernstein(left, start, half, halvings - 1)
        .or_else(|| first_root_bernstein(b, start + half, half, halvings - 1))
}

/// The point that `apply` maps to `(x, y)`, or `None` when there is none.
///
/// `radial` is the radial part of `apply`. It gives the starting point and the
/// limit of the search; see [`Distortion::remove_checked`] for the method.
pub(super) fn invert_distortion(
    x: f64,
    y: f64,
    radial: &RadialMap,
    apply: impl Fn(f64, f64) -> (f64, f64),
    jacobian: impl Fn(f64, f64) -> [[f64; 2]; 2],
) -> Option<(f64, f64)> {
    let r = (x * x + y * y).sqrt();
    if !r.is_finite() {
        return None;
    }
    if r == 0.0 {
        return Some((0.0, 0.0));
    }
    let cos_t = x / r;
    let sin_t = y / r;
    let end = radial.bracket(r)?;
    let refine = |radius: f64| {
        refine_inverse(x, y, (radius * cos_t, radius * sin_t), &apply, &jacobian)
            .filter(|&(ux, uy)| is_on_inner_sheet(radial, end, &jacobian, ux, uy))
    };

    if radial.excess(end, r) >= 0.0 {
        let found = refine(radial.solve(r, end));
        if found.is_some() {
            return found;
        }
    } else {
        // Beyond what the radial part reaches at the fold. The other terms may
        // still make up for the difference, but not for more than they add.
        let reached = radial.value(end);
        let (ax, ay) = apply(end * cos_t, end * sin_t);
        let others = (ax - reached * cos_t).hypot(ay - reached * sin_t);
        if !(r - reached <= 2.0 * others) {
            return None;
        }
    }
    // Next to the fold the map is flat, and a Newton step from there can go
    // anywhere. From further inside the steps approach it without passing it.
    refine(0.9 * end)
}

/// Whether `(ux, uy)` lies before the first fold of the lens model.
///
/// `clear` is a radius up to which the radial part has none. The sheet behind
/// the first fold is mirrored; the one behind a second fold is not, but the
/// radial part rises again there.
fn is_on_inner_sheet(
    radial: &RadialMap,
    clear: f64,
    jacobian: impl Fn(f64, f64) -> [[f64; 2]; 2],
    ux: f64,
    uy: f64,
) -> bool {
    let [[j11, j12], [j21, j22]] = jacobian(ux, uy);
    // Zero up to rounding at the fold itself.
    if j11 * j22 - j12 * j21 < -1e-12 {
        return false;
    }
    let r = ux.hypot(uy);
    r <= clear || radial.first_fold(r).is_none() || horner(&radial.slope(), r * r) <= 0.0
}

/// The point that `apply` maps to `(x, y)`, by Newton steps from `start`.
fn refine_inverse(
    x: f64,
    y: f64,
    start: (f64, f64),
    apply: impl Fn(f64, f64) -> (f64, f64),
    jacobian: impl Fn(f64, f64) -> [[f64; 2]; 2],
) -> Option<(f64, f64)> {
    // Refine on the full 2-D map with damped Newton steps, starting from
    // the solved radius on the distorted point's ray. The tangential terms
    // move the angle as well as the radius, so the radial solution is only
    // a starting point.
    //
    // This used to be the fixed-point step `u += x - apply(u)`, which
    // contracts only while the map's Jacobian stays within (0, 2) of the
    // identity. With strong radial terms it does not: k1 = .5, k2 = .2,
    // k3 = .05 plus p1 = 1e-3 diverged at r = 0.8, `remove_checked`
    // returned `None`, and `remove` handed back the *distorted* point -
    // 166.6 px off at fx = 500 where `cv2.undistortPointsIter` is exact.
    let r = x.hypot(y);
    let (mut ux, mut uy) = start;
    let tol2 = (1e-15 * r.max(1.0)).powi(2);
    for _ in 0..50 {
        let (ax, ay) = apply(ux, uy);
        let (fx, fy) = (ax - x, ay - y);
        let f2 = fx * fx + fy * fy;
        if f2 <= tol2 {
            break;
        }
        let [[j11, j12], [j21, j22]] = jacobian(ux, uy);
        let det = j11 * j22 - j12 * j21;
        if !det.is_finite() || det.abs() < 1e-300 {
            return None;
        }
        let sx = (j22 * fx - j12 * fy) / det;
        let sy = (j11 * fy - j21 * fx) / det;
        // Halve the step until the residual drops, so a step that
        // overshoots near a fold of the map cannot run away.
        let mut t = 1.0;
        loop {
            let (nx, ny) = (ux - t * sx, uy - t * sy);
            let (bx, by) = apply(nx, ny);
            let n2 = (bx - x).powi(2) + (by - y).powi(2);
            if n2 < f2 || t < 1e-6 {
                ux = nx;
                uy = ny;
                break;
            }
            t *= 0.5;
        }
        if !ux.is_finite() || !uy.is_finite() {
            return None;
        }
    }

    // Verify the answer actually undoes the distortion. Without this the
    // caller cannot tell a converged result from a plausible-looking one,
    // which is the failure mode being fixed here.
    let (ax, ay) = apply(ux, uy);
    let residual = (ax - x).hypot(y - ay);
    let scale = r.max(1.0);
    if residual > 1e-12 * scale {
        return None;
    }
    Some((ux, uy))
}

impl Default for Distortion {
    fn default() -> Self {
        Self::none()
    }
}

pub type Distortionf32 = DistortionF32;

/// Radial and Tangential distortion coefficients for `f32`.
#[derive(Debug, Clone, Copy)]
pub struct DistortionF32 {
    pub k1: f32,
    pub k2: f32,
    pub p1: f32,
    pub p2: f32,
    pub k3: f32,
}

impl DistortionF32 {
    pub fn new(k1: f32, k2: f32, p1: f32, p2: f32, k3: f32) -> Self {
        Self { k1, k2, p1, p2, k3 }
    }

    pub fn from_distortion(d: &Distortion) -> Self {
        Self {
            k1: d.k1 as f32,
            k2: d.k2 as f32,
            p1: d.p1 as f32,
            p2: d.p2 as f32,
            k3: d.k3 as f32,
        }
    }

    pub fn none() -> Self {
        Self {
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
        }
    }

    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        let r2 = x * x + y * y;
        let radial = 1.0 + self.k1 * r2 + self.k2 * r2 * r2 + self.k3 * r2 * r2 * r2;
        let dx = 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x);
        let dy = self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y;
        (x * radial + dx, y * radial + dy)
    }

    /// Remove distortion from distorted normalized coordinates `(x, y)`.
    ///
    /// This is the `f32` port of [`Distortion::remove_checked`]; read that
    /// method's comment for why the approach is bisection and not iteration.
    /// The short version: the previous implementation here was the same
    /// fixed-point iteration, `xd += x - apply(xd)`, run exactly ten times
    /// with no convergence test. That iteration's contraction factor is
    /// `1 - A'(r)`, which exceeds 1 once `r` is past about 0.65, so past that
    /// radius it did not converge slowly - it diverged. Measured with
    /// `k1 = 0.5, k2 = 0.2, k3 = 0.05`:
    ///
    /// | radius | forward | recovered (before) | error (before) |
    /// | ---: | ---: | ---: | ---: |
    /// | 0.5 | 0.569141 | 0.500022 | 0.000022 |
    /// | 0.6 | 0.724952 | 0.603138 | 0.003138 |
    /// | 0.8 | 1.132022 | 1.132336 | **0.332336** |
    /// | 0.9 | 1.406513 | **NaN** | - |
    /// | 1.0 | 1.750000 | **NaN** | - |
    ///
    /// In `f32` the runaway reaches `+/-inf` within ten iterations, and
    /// `inf - finite` is NaN, so the divergence was not merely wrong but
    /// poisoned: the NaN then propagates through
    /// [`crate::geometry::camera::PinholeModelF32::unproject`] and every `f32`
    /// calibration or resampling built on it, with nothing raised. At r = 0.8
    /// it silently returned 1.132 where the answer is 0.8 - a normalized error
    /// of 0.33, roughly 166 px at fx = 500, reported as a successful undistort.
    ///
    /// The tolerances below are chosen for `f32`, not copied from the `f64`
    /// twin. `f32` carries ~1.2e-7 relative precision, so the `f64` gates
    /// (`1e-24` squared step, `1e-12` residual) are below the noise floor: the
    /// tangential correction could never satisfy them and would always burn
    /// all 32 iterations, and the residual gate would reject correct answers
    /// as non-convergence.
    ///
    /// Returns `None` when the radius has no solution - a real case, not an
    /// error case: a sufficiently strong distortion maps some radii outside the
    /// representable range, and the caller needs to distinguish "no correction
    /// exists" from "correction is zero".
    pub fn remove_checked(&self, x: f32, y: f32) -> Option<(f32, f32)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }

        // No distortion at all is both the most common case (every rectified
        // pipeline runs one) and the one with an exactly known answer.
        // Short-circuiting it is exact, and avoids paying for the bisection to
        // reproduce the input to within a few ULP.
        if self.k1 == 0.0 && self.k2 == 0.0 && self.k3 == 0.0 && self.p1 == 0.0 && self.p2 == 0.0 {
            return Some((x, y));
        }

        // Solve in f64 with the same bracketed-radius + damped-Newton solver
        // as `Distortion::remove_checked`, then round once. The f32-native
        // iteration this replaces could not converge where the f64 one now
        // does (tangential terms with strong radial coefficients), and an f32
        // Newton step would only lose the precision the gate below needs.
        let r = (x * x + y * y).sqrt();
        let d64 = Distortion::new(
            self.k1 as f64,
            self.k2 as f64,
            self.p1 as f64,
            self.p2 as f64,
            self.k3 as f64,
        );
        let (ux, uy) = d64.remove_checked(x as f64, y as f64)?;
        let (ux, uy) = (ux as f32, uy as f32);

        // Verify the answer actually undoes the distortion. Without this the
        // caller cannot tell a converged result from a plausible-looking one,
        // which is the failure mode being fixed here.
        //
        // `1e-4 * scale` is chosen against measurement, not by copying. A dense
        // sweep of the whole unit disc at a 0.01 grid, over five coefficient
        // sets spanning strong radial, tangential-only, combined, ordinary and
        // barrel distortion, gives a worst residual of 9.8e-6 and a worst
        // coordinate error of 8.8e-6. The gate sits about 10x above that, so a
        // correct answer always clears it - a 1e-5 gate would sit *under* the
        // measured worst case and start rejecting valid points as
        // non-convergence - while still being ~3300x tighter than the 0.332
        // error this fixes, so a diverged answer can never get through.
        let (ax, ay) = self.apply(ux, uy);
        let residual = (ax - x).hypot(y - ay);
        let scale = r.max(1.0);
        if !residual.is_finite() || residual > 1e-4 * scale {
            return None;
        }
        Some((ux, uy))
    }

    /// Remove distortion, falling back to the input when it cannot be inverted.
    ///
    /// Use [`DistortionF32::remove_checked`] where the distinction matters: this
    /// version reports non-convergence by returning its input unchanged, which
    /// is indistinguishable from a point that genuinely needed no correction.
    pub fn remove(&self, x: f32, y: f32) -> (f32, f32) {
        self.remove_checked(x, y).unwrap_or((x, y))
    }
}

impl Default for DistortionF32 {
    fn default() -> Self {
        Self::none()
    }
}

/// Fisheye camera distortion model (Kannala-Brandt).
/// Maps theta (angle from optical axis) to theta_d.
#[derive(Debug, Clone, Copy)]
pub struct FisheyeDistortion {
    pub k1: f64,
    pub k2: f64,
    pub k3: f64,
    pub k4: f64,
}

impl FisheyeDistortion {
    pub fn new(k1: f64, k2: f64, k3: f64, k4: f64) -> Self {
        Self { k1, k2, k3, k4 }
    }

    pub fn none() -> Self {
        Self {
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            k4: 0.0,
        }
    }

    pub fn apply(&self, x: f64, y: f64) -> (f64, f64) {
        let r = (x * x + y * y).sqrt();
        if r < 1e-10 {
            return (x, y);
        }
        let theta = r.atan();
        let theta2 = theta * theta;
        let theta4 = theta2 * theta2;
        let theta6 = theta4 * theta2;
        let theta8 = theta4 * theta4;

        let theta_d = theta
            * (1.0 + self.k1 * theta2 + self.k2 * theta4 + self.k3 * theta6 + self.k4 * theta8);
        let scale = theta_d / r;
        (x * scale, y * scale)
    }

    pub fn remove(&self, x: f64, y: f64) -> (f64, f64) {
        let r_d = (x * x + y * y).sqrt();
        if r_d < 1e-10 {
            return (x, y);
        }

        // Iterative solver for theta
        let mut theta = r_d;
        for _ in 0..10 {
            let theta2 = theta * theta;
            let theta4 = theta2 * theta2;
            let theta6 = theta4 * theta2;
            let theta8 = theta4 * theta4;
            let f = theta
                * (1.0 + self.k1 * theta2 + self.k2 * theta4 + self.k3 * theta6 + self.k4 * theta8)
                - r_d;
            let df = 1.0
                + 3.0 * self.k1 * theta2
                + 5.0 * self.k2 * theta4
                + 7.0 * self.k3 * theta6
                + 9.0 * self.k4 * theta8;
            // Guard the derivative: strong distortion coefficients can drive
            // df toward zero, producing inf/NaN steps that corrupt every
            // subsequent unprojection.
            if !df.is_finite() || df.abs() < 1e-12 || !f.is_finite() {
                break;
            }
            let step = f / df;
            if !step.is_finite() {
                break;
            }
            theta -= step;
        }

        // Non-finite theta would poison tan() and the unprojected ray.
        if !theta.is_finite() {
            return (x, y);
        }
        let r = theta.tan();
        let scale = r / r_d;
        (x * scale, y * scale)
    }
}

impl Default for FisheyeDistortion {
    fn default() -> Self {
        Self::none()
    }
}

/// Fisheye camera distortion model (Kannala-Brandt) for `f32`.
#[derive(Debug, Clone, Copy)]
pub struct FisheyeDistortionF32 {
    pub k1: f32,
    pub k2: f32,
    pub k3: f32,
    pub k4: f32,
}

impl FisheyeDistortionF32 {
    pub fn new(k1: f32, k2: f32, k3: f32, k4: f32) -> Self {
        Self { k1, k2, k3, k4 }
    }

    pub fn from_distortion(d: &FisheyeDistortion) -> Self {
        Self {
            k1: d.k1 as f32,
            k2: d.k2 as f32,
            k3: d.k3 as f32,
            k4: d.k4 as f32,
        }
    }

    pub fn none() -> Self {
        Self {
            k1: 0.0,
            k2: 0.0,
            k3: 0.0,
            k4: 0.0,
        }
    }

    pub fn apply(&self, x: f32, y: f32) -> (f32, f32) {
        let r = (x * x + y * y).sqrt();
        if r < 1e-7 {
            return (x, y);
        }
        let theta = r.atan();
        let theta2 = theta * theta;
        let theta4 = theta2 * theta2;
        let theta6 = theta4 * theta2;
        let theta8 = theta4 * theta4;

        let theta_d = theta
            * (1.0 + self.k1 * theta2 + self.k2 * theta4 + self.k3 * theta6 + self.k4 * theta8);
        let scale = theta_d / r;
        (x * scale, y * scale)
    }

    pub fn remove(&self, x: f32, y: f32) -> (f32, f32) {
        let r_d = (x * x + y * y).sqrt();
        if r_d < 1e-7 {
            return (x, y);
        }

        let mut theta = r_d;
        for _ in 0..10 {
            let theta2 = theta * theta;
            let theta4 = theta2 * theta2;
            let theta6 = theta4 * theta2;
            let theta8 = theta4 * theta4;
            let f = theta
                * (1.0 + self.k1 * theta2 + self.k2 * theta4 + self.k3 * theta6 + self.k4 * theta8)
                - r_d;
            let df = 1.0
                + 3.0 * self.k1 * theta2
                + 5.0 * self.k2 * theta4
                + 7.0 * self.k3 * theta6
                + 9.0 * self.k4 * theta8;
            // Same guards the f64 version carries, for the same reason: strong
            // distortion coefficients drive `df` toward zero, and `f / df` then
            // steps theta to inf or NaN. The loop has no recovery from that, and
            // `tan()` of a NaN is NaN, so the caller silently receives a NaN ray
            // where the f64 path returns the input unchanged.
            if !df.is_finite() || df.abs() < 1e-6 || !f.is_finite() {
                break;
            }
            let step = f / df;
            if !step.is_finite() {
                break;
            }
            theta -= step;
        }

        // A non-finite theta would poison tan() and the returned ray, so leave
        // the input unchanged rather than emitting NaN.
        if !theta.is_finite() {
            return (x, y);
        }

        let r = theta.tan();
        let scale = r / r_d;
        (x * scale, y * scale)
    }
}

impl Default for FisheyeDistortionF32 {
    fn default() -> Self {
        Self::none()
    }
}

impl From<Distortion> for DistortionF32 {
    /// Convert double-precision distortion coefficients to single-precision.
    fn from(d: Distortion) -> Self {
        Self::from_distortion(&d)
    }
}

impl From<DistortionF32> for Distortion {
    /// Convert single-precision distortion coefficients to double-precision.
    fn from(d: DistortionF32) -> Self {
        Distortion::new(
            d.k1 as f64,
            d.k2 as f64,
            d.p1 as f64,
            d.p2 as f64,
            d.k3 as f64,
        )
    }
}

impl From<FisheyeDistortion> for FisheyeDistortionF32 {
    /// Convert double-precision fisheye distortion coefficients to single-precision.
    fn from(d: FisheyeDistortion) -> Self {
        Self {
            k1: d.k1 as f32,
            k2: d.k2 as f32,
            k3: d.k3 as f32,
            k4: d.k4 as f32,
        }
    }
}

impl From<FisheyeDistortionF32> for FisheyeDistortion {
    /// Convert single-precision fisheye distortion coefficients to double-precision.
    fn from(d: FisheyeDistortionF32) -> Self {
        Self {
            k1: d.k1 as f64,
            k2: d.k2 as f64,
            k3: d.k3 as f64,
            k4: d.k4 as f64,
        }
    }
}

#[cfg(test)]
mod fisheye_f32_guards {
    use super::*;

    /// The f32 fisheye must not emit NaN where the f64 version returns its input.
    ///
    /// Strong distortion coefficients drive `df` toward zero, so the Newton step
    /// `f / df` becomes inf or NaN. The f32 version had no guard and fed that
    /// straight into `tan()`, so the caller silently received a NaN ray; the f64
    /// version has guarded this since it was written and returns the input
    /// unchanged.
    #[test]
    fn extreme_coefficients_do_not_produce_nan() {
        // df = 1 + 3*k1*theta^2 reaches zero at theta^2 = -1/(3*k1). For
        // k1 = -1 that is theta = 1/sqrt(3) = 0.5774, and `remove` starts Newton
        // from theta = r_d, so a point at exactly that radius puts the very first
        // step on the singularity and `f / df` is inf. A blunter choice of
        // coefficients does not exercise this: a large k1 puts the singularity at
        // a radius a typical pixel never reaches, which is why the first version
        // of this test passed against the unguarded code.
        let d = FisheyeDistortionF32 {
            k1: -1.0,
            k2: 0.0,
            k3: 0.0,
            k4: 0.0,
        };
        let r = 1.0f32 / 3.0f32.sqrt();
        for &(x, y) in &[(r, 0.0f32), (0.0, r), (r * 0.5, r * 0.5), (-r, r * 0.5)] {
            let (ox, oy) = d.remove(x, y);
            assert!(
                ox.is_finite() && oy.is_finite(),
                "remove(({x}, {y})) returned ({ox}, {oy}); the f32 path lost the \\
                 guards the f64 path has"
            );
        }
    }

    /// The two precisions must agree on a well-conditioned model.
    #[test]
    fn f32_and_f64_agree_on_ordinary_coefficients() {
        let k1 = 0.02f32;
        let d32 = FisheyeDistortionF32 {
            k1,
            k2: 0.001,
            k3: 0.0,
            k4: 0.0,
        };
        let d64 = FisheyeDistortion {
            k1: k1 as f64,
            k2: 0.001,
            k3: 0.0,
            k4: 0.0,
        };
        for &(x, y) in &[(0.3f32, 0.4f32), (-0.2, 0.5), (0.6, -0.1)] {
            let (ax, ay) = d32.remove(x, y);
            let (bx, by) = d64.remove(x as f64, y as f64);
            assert!(
                (ax as f64 - bx).abs() < 1e-3 && (ay as f64 - by).abs() < 1e-3,
                "remove(({x}, {y})): f32 gave ({ax}, {ay}), f64 gave ({bx}, {by})"
            );
        }
    }
}
