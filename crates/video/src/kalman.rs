//! Kalman Filter implementations
//!
//! Two variants:
//! - [`DynamicKalmanFilter`]: Runtime-sized matrices, OpenCV-compatible API
//! - [`KalmanFilter`]: Compile-time-sized, const-generic, with EKF support

use nalgebra::{DMatrix, DVector, SMatrix, SVector};
use std::fmt::Debug;

// ============================================================
// Dynamic Kalman Filter (runtime-sized, OpenCV-style API)
// ============================================================

pub struct DynamicKalmanFilter {
    pub state_pre: DVector<f64>,
    pub state_post: DVector<f64>,
    pub trans_matrix: DMatrix<f64>,
    pub control_matrix: DMatrix<f64>,
    pub meas_matrix: DMatrix<f64>,
    pub process_noise_cov: DMatrix<f64>,
    pub meas_noise_cov: DMatrix<f64>,
    pub error_cov_pre: DMatrix<f64>,
    pub gain: DMatrix<f64>,
    pub error_cov_post: DMatrix<f64>,
}

impl DynamicKalmanFilter {
    pub fn new(dynam_params: usize, meas_params: usize, control_params: usize) -> Self {
        Self {
            state_pre: DVector::zeros(dynam_params),
            state_post: DVector::zeros(dynam_params),
            trans_matrix: DMatrix::identity(dynam_params, dynam_params),
            control_matrix: DMatrix::zeros(dynam_params, control_params),
            meas_matrix: DMatrix::zeros(meas_params, dynam_params),
            process_noise_cov: DMatrix::identity(dynam_params, dynam_params),
            meas_noise_cov: DMatrix::identity(meas_params, meas_params),
            error_cov_pre: DMatrix::zeros(dynam_params, dynam_params),
            gain: DMatrix::zeros(dynam_params, meas_params),
            // `cv::KalmanFilter::init` starts `errorCovPost` at zero (only the
            // transition matrix and the two noise covariances are identity).
            // An identity here inflated the first prediction by `F Fᵀ` and
            // moved the first correction off OpenCV's.
            error_cov_post: DMatrix::zeros(dynam_params, dynam_params),
        }
    }

    /// Time update, as `cv::KalmanFilter::predict`.
    ///
    /// Like OpenCV, the prediction is also copied into `state_post` /
    /// `error_cov_post`, so a frame without a measurement (an occluded target)
    /// leaves the filter at its prediction and the next `predict` extrapolates
    /// from there. Without the copy every consecutive `predict` restarted from
    /// the last *corrected* state: the predicted track froze in place and its
    /// covariance never grew past one step of process noise.
    pub fn predict(&mut self, control: Option<&DVector<f64>>) -> &DVector<f64> {
        self.state_pre = &self.trans_matrix * &self.state_post;
        if let Some(u) = control {
            self.state_pre += &self.control_matrix * u;
        }
        self.error_cov_pre =
            &self.trans_matrix * &self.error_cov_post * self.trans_matrix.transpose()
                + &self.process_noise_cov;
        self.state_post.clone_from(&self.state_pre);
        self.error_cov_post.clone_from(&self.error_cov_pre);
        &self.state_pre
    }

    pub fn correct(&mut self, measurement: &DVector<f64>) -> &DVector<f64> {
        let s = &self.meas_matrix * &self.error_cov_pre * self.meas_matrix.transpose()
            + &self.meas_noise_cov;
        self.gain =
            &self.error_cov_pre * self.meas_matrix.transpose() * innovation_covariance_inverse(&s);
        let innovation = measurement - &self.meas_matrix * &self.state_pre;
        self.state_post = &self.state_pre + &self.gain * innovation;
        let i = DMatrix::identity(self.state_post.len(), self.state_post.len());
        let i_kh = &i - &self.gain * &self.meas_matrix;
        self.error_cov_post = &i_kh * &self.error_cov_pre * i_kh.transpose()
            + &self.gain * &self.meas_noise_cov * self.gain.transpose();
        &self.state_post
    }
}

// ============================================================
// Const-generic Kalman Filter + EKF (from slam/src/kalman.rs)
// ============================================================

#[derive(Debug, Clone)]
pub struct KalmanFilterState<const N: usize> {
    pub x: SVector<f64, N>,
    pub p: SMatrix<f64, N, N>,
}

impl<const N: usize> KalmanFilterState<N> {
    pub fn new(x: SVector<f64, N>, p: SMatrix<f64, N, N>) -> Self {
        Self { x, p }
    }
    pub fn zero() -> Self {
        Self {
            x: SVector::zeros(),
            p: SMatrix::identity() * 1000.0,
        }
    }
    pub fn std_dev(&self) -> SVector<f64, N> {
        self.p.diagonal().map(|v| v.sqrt())
    }
}

/// Inverse of the innovation covariance `S = H P Hᵀ + R`.
///
/// **The pseudo-inverse, not `try_inverse().unwrap_or(zeros)`.**
///
/// `S` is singular whenever `R` is and `H P Hᵀ` is rank-deficient, which a
/// caller reaches by asking for perfect trust in its measurements - the
/// documented `utils::constant_velocity_2d(dt, q, 0.0)`. Measured with
/// `R = 0`, `P = diag(1, 0, 0, 0)` and `H` observing `(x, y)`:
///
/// ```text
/// S = [[1, 0], [0, 0]]
/// try_inverse() -> None,  so the old code substituted K = 0
/// ```
///
/// `K = 0` is not a neutral value: it means *ignore the measurement*. The state
/// did not move and the covariance did not shrink - `0.000e0` for both, on a
/// measurement that should have been taken exactly, since `x` is perfectly
/// observable and the correct gain there is 1.0. The caller sees a filter that
/// looks maximally confident and perfectly consistent, with nothing to indicate
/// it stopped listening.
///
/// The correct limit of a Kalman gain as `S` becomes singular is the
/// pseudo-inverse, which for that same input gives `S⁺ = [[1, 0], [0, 0]]` and
/// therefore a gain of 1.0 on `x` - the measurement is taken. The pseudo-inverse
/// also agrees with the true inverse to numerical precision whenever `S` is
/// invertible, so this is not a special case: it is the general answer.
///
/// Singular values below `1e-13` of the largest one count as zero. The threshold
/// must be relative: with a fixed `1e-6`, a filter in normalised image
/// coordinates, whose variances are smaller than that, ignored every
/// measurement. It must also be small, because sensors with different units have
/// variances of different sizes. A matrix with a non-finite entry gives NaN, which
/// keeps the failure visible in the state.
///
/// Not `DMatrix::pseudo_inverse`: nalgebra 0.35 gives wrong singular values for
/// some matrices without full rank, see [`cv_math::linalg::svd`].
fn innovation_covariance_inverse(s: &DMatrix<f64>) -> DMatrix<f64> {
    let (rows, columns) = s.shape();
    let Ok((mut u, sigma, vt)) = cv_math::linalg::svd(s) else {
        return DMatrix::from_element(columns, rows, f64::NAN);
    };
    let least = 1e-13 * sigma.max();
    for (mut column, &value) in u.column_iter_mut().zip(&sigma) {
        column *= if value > least { 1.0 / value } else { 0.0 };
    }
    vt.tr_mul(&u.transpose())
}

/// The gain `P Hᵀ S⁻¹`.
fn gain<const N: usize, const M: usize>(
    p: &SMatrix<f64, N, N>,
    h: &SMatrix<f64, M, N>,
    s: &SMatrix<f64, M, M>,
) -> SMatrix<f64, N, M> {
    let inverse = innovation_covariance_inverse(&DMatrix::from_column_slice(M, M, s.as_slice()));
    p * h.transpose() * SMatrix::<f64, M, M>::from_column_slice(inverse.as_slice())
}

#[derive(Debug, Clone)]
pub struct KalmanFilter<const N: usize, const M: usize> {
    pub f: SMatrix<f64, N, N>,
    pub b: SMatrix<f64, N, N>,
    pub h: SMatrix<f64, M, N>,
    pub q: SMatrix<f64, N, N>,
    pub r: SMatrix<f64, M, M>,
}

impl<const N: usize, const M: usize> KalmanFilter<N, M> {
    pub fn new(
        f: SMatrix<f64, N, N>,
        b: SMatrix<f64, N, N>,
        h: SMatrix<f64, M, N>,
        q: SMatrix<f64, N, N>,
        r: SMatrix<f64, M, M>,
    ) -> Self {
        Self { f, b, h, q, r }
    }

    pub fn predict(&self, state: &mut KalmanFilterState<N>, u: &SVector<f64, N>) {
        state.x = self.f * state.x + self.b * u;
        state.p = self.f * state.p * self.f.transpose() + self.q;
    }

    pub fn update(&self, state: &mut KalmanFilterState<N>, z: &SVector<f64, M>) {
        let y = z - self.h * state.x;
        let s = self.h * state.p * self.h.transpose() + self.r;
        let k = gain(&state.p, &self.h, &s);
        state.x += k * y;
        let i = SMatrix::<f64, N, N>::identity();
        let i_kh = i - k * self.h;
        state.p = i_kh * state.p * i_kh.transpose() + k * self.r * k.transpose();
    }

    pub fn step(&self, state: &mut KalmanFilterState<N>, u: &SVector<f64, N>, z: &SVector<f64, M>) {
        self.predict(state, u);
        self.update(state, z);
    }
}

pub struct ExtendedKalmanFilter<const N: usize, const M: usize> {
    pub q: SMatrix<f64, N, N>,
    pub r: SMatrix<f64, M, M>,
}

impl<const N: usize, const M: usize> ExtendedKalmanFilter<N, M> {
    pub fn new(q: SMatrix<f64, N, N>, r: SMatrix<f64, M, M>) -> Self {
        Self { q, r }
    }

    pub fn predict<F: Fn(&SVector<f64, N>) -> SVector<f64, N>>(
        &self,
        state: &mut KalmanFilterState<N>,
        f: F,
        jacobian_f: &SMatrix<f64, N, N>,
    ) {
        state.x = f(&state.x);
        state.p = jacobian_f * state.p * jacobian_f.transpose() + self.q;
    }

    pub fn update<H: Fn(&SVector<f64, N>) -> SVector<f64, M>>(
        &self,
        state: &mut KalmanFilterState<N>,
        h: H,
        jacobian_h: &SMatrix<f64, M, N>,
        z: &SVector<f64, M>,
    ) {
        let y = z - h(&state.x);
        let s = jacobian_h * state.p * jacobian_h.transpose() + self.r;
        let k = gain(&state.p, jacobian_h, &s);
        state.x += k * y;
        let i = SMatrix::<f64, N, N>::identity();
        let i_kh = i - k * jacobian_h;
        state.p = i_kh * state.p * i_kh.transpose() + k * self.r * k.transpose();
    }
}

pub mod utils {
    use super::*;

    pub fn constant_velocity_2d(
        dt: f64,
        process_noise: f64,
        measurement_noise: f64,
    ) -> KalmanFilter<4, 2> {
        let f = SMatrix::<f64, 4, 4>::new(
            1.0, 0.0, dt, 0.0, 0.0, 1.0, 0.0, dt, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        );
        let b = SMatrix::<f64, 4, 4>::identity();
        let h = SMatrix::<f64, 2, 4>::new(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let q = SMatrix::<f64, 4, 4>::identity() * process_noise;
        let r = SMatrix::<f64, 2, 2>::identity() * measurement_noise;
        KalmanFilter::new(f, b, h, q, r)
    }

    pub fn constant_acceleration_2d(
        dt: f64,
        process_noise: f64,
        measurement_noise: f64,
    ) -> KalmanFilter<6, 2> {
        let dt2 = dt * dt / 2.0;
        let f = SMatrix::<f64, 6, 6>::new(
            1.0, 0.0, dt, 0.0, dt2, 0.0, 0.0, 1.0, 0.0, dt, 0.0, dt2, 0.0, 0.0, 1.0, 0.0, dt, 0.0,
            0.0, 0.0, 0.0, 1.0, 0.0, dt, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0,
        );
        let b = SMatrix::<f64, 6, 6>::identity();
        let h =
            SMatrix::<f64, 2, 6>::new(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0);
        let q = SMatrix::<f64, 6, 6>::identity() * process_noise;
        let r = SMatrix::<f64, 2, 2>::identity() * measurement_noise;
        KalmanFilter::new(f, b, h, q, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dynamic_kalman_predict() {
        let mut kf = DynamicKalmanFilter::new(2, 2, 0);
        kf.trans_matrix = DMatrix::identity(2, 2);
        kf.state_post = DVector::from_vec(vec![1.0, 2.0]);
        kf.predict(None);
        assert!((kf.state_pre[0] - 1.0).abs() < 1e-9);
        assert!((kf.state_pre[1] - 2.0).abs() < 1e-9);
    }

    #[test]
    fn test_dynamic_kalman_correct() {
        let mut kf = DynamicKalmanFilter::new(2, 2, 0);
        kf.meas_matrix = DMatrix::identity(2, 2);
        kf.state_pre = DVector::from_vec(vec![0.0, 0.0]);
        kf.error_cov_pre = DMatrix::identity(2, 2);
        let z = DVector::from_vec(vec![1.0, 1.0]);
        kf.correct(&z);
        // State should move towards measurement
        assert!(kf.state_post[0] > 0.0);
        assert!(kf.state_post[1] > 0.0);
    }

    #[test]
    fn test_kalman_filter_2d() {
        let kf = utils::constant_velocity_2d(0.1, 0.01, 0.1);
        let mut state = KalmanFilterState::zero();
        let u = SVector::<f64, 4>::zeros();
        for z in [
            SVector::<f64, 2>::new(1.0, 1.0),
            SVector::<f64, 2>::new(1.1, 1.1),
            SVector::<f64, 2>::new(1.2, 1.2),
        ] {
            kf.step(&mut state, &u, &z);
        }
        assert!(state.x[0] > 0.5);
        assert!(state.x[1] > 0.5);
    }

    #[test]
    fn test_ekf_update() {
        let ekf = ExtendedKalmanFilter::<4, 2>::new(
            SMatrix::<f64, 4, 4>::identity() * 0.01,
            SMatrix::<f64, 2, 2>::identity() * 0.1,
        );
        let mut state = KalmanFilterState::new(
            SVector::<f64, 4>::new(0.0, 0.0, 1.0, 1.0),
            SMatrix::<f64, 4, 4>::identity(),
        );
        let h = |x: &SVector<f64, 4>| SVector::<f64, 2>::new(x[0], x[1]);
        let jacobian_h = SMatrix::<f64, 2, 4>::new(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0);
        let z = SVector::<f64, 2>::new(1.0, 1.0);
        ekf.update(&mut state, h, &jacobian_h, &z);
        assert!(state.x[0] > 0.0);
        assert!(state.x[1] > 0.0);
    }

    #[test]
    fn test_std_dev() {
        let state = KalmanFilterState::new(
            SVector::<f64, 2>::new(0.0, 0.0),
            SMatrix::<f64, 2, 2>::new(4.0, 0.0, 0.0, 9.0),
        );
        let std_dev = state.std_dev();
        assert!((std_dev[0] - 2.0).abs() < 1e-6);
        assert!((std_dev[1] - 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_kalman_correct_analytical() {
        // With identity H, identity P_pre, identity R:
        //   S = H * P_pre * H^T + R = I + I = 2I
        //   K = P_pre * H^T * S^{-1} = I * I * (2I)^{-1} = 0.5 * I
        //   x_post = x_pre + K * (z - H * x_pre) = 0 + 0.5 * (z - 0) = 0.5 * z
        //
        // For z = (2, 4): x_post = (1, 2)
        let mut kf = DynamicKalmanFilter::new(2, 2, 0);
        kf.meas_matrix = DMatrix::identity(2, 2);
        kf.state_pre = DVector::from_vec(vec![0.0, 0.0]);
        kf.error_cov_pre = DMatrix::identity(2, 2);
        kf.meas_noise_cov = DMatrix::identity(2, 2);

        let z = DVector::from_vec(vec![2.0, 4.0]);
        kf.correct(&z);

        // Kalman gain should be 0.5 * I
        assert!(
            (kf.gain[(0, 0)] - 0.5).abs() < 1e-9,
            "K[0,0] should be 0.5, got {}",
            kf.gain[(0, 0)]
        );
        assert!(
            (kf.gain[(1, 1)] - 0.5).abs() < 1e-9,
            "K[1,1] should be 0.5, got {}",
            kf.gain[(1, 1)]
        );
        assert!(
            (kf.gain[(0, 1)]).abs() < 1e-9,
            "K[0,1] should be 0, got {}",
            kf.gain[(0, 1)]
        );
        assert!(
            (kf.gain[(1, 0)]).abs() < 1e-9,
            "K[1,0] should be 0, got {}",
            kf.gain[(1, 0)]
        );

        // State should move from (0,0) to (1,2)
        assert!(
            (kf.state_post[0] - 1.0).abs() < 1e-9,
            "state_post[0] should be 1.0, got {}",
            kf.state_post[0]
        );
        assert!(
            (kf.state_post[1] - 2.0).abs() < 1e-9,
            "state_post[1] should be 2.0, got {}",
            kf.state_post[1]
        );
    }
}
