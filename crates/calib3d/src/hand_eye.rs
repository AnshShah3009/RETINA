//! Hand-eye calibration (AX = XB) and robot-world/hand-eye calibration
//! (AX = ZB), with the solvers that OpenCV offers.
//!
//! On noisy poses the methods give slightly different answers; each agrees with
//! its namesake in `cv2.calibrateHandEye` or `cv2.calibrateRobotWorldHandEye`.
//! Where OpenCV gives a wrong answer or none, these do better:
//!
//! - Motions that do not turn about at least two different axes leave the answer
//!   open, and are refused.
//! - Close to half a turn, noise can give the two quaternions of a motion opposite
//!   signs. The signs are matched before a solver sees them.
//! - A camera mounted turned by 180 degrees, where the parameters of Tsai and Lenz
//!   are infinite, is solved as any other.
//! - Tsai's method uses only motions of about 17 to 116 degrees. If these do not
//!   turn about two clearly different axes, it uses all of them.
//!
//! Conventions follow OpenCV:
//! - `calibrate_hand_eye` receives `gripper2base` and `target2cam` poses and
//!   returns `cam2gripper` (X in A·X = X·B).
//! - `calibrate_robot_world_hand_eye` receives `world2cam` and
//!   `base2gripper` poses and solves A·X = Z·B for X = `base2world` and
//!   Z = `gripper2cam`.
//!
//! The solvers follow `modules/calib3d/src/calibration_handeye.cpp` of OpenCV
//! (Apache-2.0) and the papers named at each method.

use nalgebra::{
    DMatrix, DVector, Matrix3, Matrix4, Quaternion, Rotation3, SMatrix, SVector, UnitQuaternion,
    Vector3, Vector4,
};

/// Method selector for [`calibrate_hand_eye`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum HandEyeMethod {
    /// R. Tsai and R. Lenz, "A New Technique for Fully Autonomous and Efficient
    /// 3D Robotics Hand/Eye Calibration", 1989. Rotation, then translation.
    #[default]
    Tsai,
    /// F. Park and B. Martin, "Robot Sensor Calibration: Solving AX = XB on the
    /// Euclidean Group", 1994. Rotation from rotation vectors, then translation.
    Park,
    /// R. Horaud and F. Dornaika, "Hand-Eye Calibration", 1995. Rotation from
    /// quaternions, then translation.
    Horaud,
    /// N. Andreff, R. Horaud and B. Espiau, "On-line Hand-Eye Calibration", 1999.
    /// Rotation and translation together, as one linear system.
    Andreff,
    /// K. Daniilidis, "Hand-Eye Calibration Using Dual Quaternions", 1998.
    /// Rotation and translation together, as one dual quaternion.
    Daniilidis,
}

/// Method selector for [`calibrate_robot_world_hand_eye`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RobotWorldHandEyeMethod {
    /// M. Shah, "Solving the Robot-World/Hand-Eye Calibration Problem Using the
    /// Kronecker Product", 2013. Rotations, then translations.
    #[default]
    Shah,
    /// A. Li, L. Wang and D. Wu, "Simultaneous Robot-World and Hand-Eye
    /// Calibration Using Dual-Quaternions and Kronecker Product", 2010.
    /// Rotations and translations together, as one linear system.
    Li,
}

type Pose = (Matrix3<f64>, Vector3<f64>);

/// Eye-in-hand calibration: solve A·X = X·B for X = `cam2gripper`.
///
/// * `r/t_gripper2base` — robot flange poses in base coordinates (per view)
/// * `r/t_target2cam` — calibration target poses in camera coordinates (per view)
///
/// Returns `(R_cam2gripper, t_cam2gripper)`, or `None` with fewer than three
/// views, uneven or non-finite input, or when the gripper does not turn about at
/// least two different axes, which leaves the transform undetermined.
///
/// ```
/// use cv_calib3d::{HandEyeMethod, calibrate_hand_eye};
/// use nalgebra::{Matrix3, Rotation3, Vector3};
///
/// // The camera sits 10 cm in front of the flange, not turned.
/// let cam2gripper = Vector3::new(0.0, 0.0, 0.1);
/// let target = Vector3::new(0.5, 0.0, 1.0);
/// let (mut rg, mut tg, mut rc, mut tc) = (vec![], vec![], vec![], vec![]);
/// for turn in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.6, 0.0], [0.3, 0.0, 0.7]] {
///     let r: Matrix3<f64> = Rotation3::new(Vector3::from(turn)).into_inner();
///     let t = Vector3::new(turn[0], turn[1], 0.2);
///     rg.push(r);
///     tg.push(t);
///     rc.push(r.transpose());
///     tc.push(r.transpose() * (target - t) - cam2gripper);
/// }
/// let (r, t) = calibrate_hand_eye(&rg, &tg, &rc, &tc, HandEyeMethod::Park).unwrap();
/// assert!((r - Matrix3::identity()).norm() < 1e-9);
/// assert!((t - cam2gripper).norm() < 1e-9);
/// ```
pub fn calibrate_hand_eye(
    r_gripper2base: &[Matrix3<f64>],
    t_gripper2base: &[Vector3<f64>],
    r_target2cam: &[Matrix3<f64>],
    t_target2cam: &[Vector3<f64>],
    method: HandEyeMethod,
) -> Option<(Matrix3<f64>, Vector3<f64>)> {
    let grippers = poses(r_gripper2base, t_gripper2base)?;
    let targets = poses(r_target2cam, t_target2cam)?;
    if grippers.len() != targets.len() {
        return None;
    }
    // With H_b2t = G_i · X · T_i the same for all views:
    //   A = G_j⁻¹ · G_i   (relative gripper motion)
    //   B = T_j · T_i⁻¹   (relative target motion, camera frame)
    let (motions, rotation) = relative_motions(grippers.len(), |i, j| {
        (
            compose(&inverse(&grippers[j]), &grippers[i]),
            compose(&targets[j], &inverse(&targets[i])),
        )
    })?;
    let (r, t) = match method {
        HandEyeMethod::Tsai => tsai(&motions)?,
        HandEyeMethod::Park => with_translation(&motions, park(&motions)?)?,
        HandEyeMethod::Horaud => with_translation(&motions, rotation)?,
        HandEyeMethod::Andreff => andreff(&motions)?,
        HandEyeMethod::Daniilidis => daniilidis(&motions)?,
    };
    (is_finite(&r) && is_finite(&t)).then_some((r, t))
}

/// Robot-world/hand-eye calibration: solve A·X = Z·B.
///
/// * inputs: `world2cam` poses (A) and `base2gripper` poses (B) per view
/// * returns `(R_base2world, t_base2world, R_gripper2cam, t_gripper2cam)`
///   i.e. X and Z from A_i·X = Z·B_i, or `None` in the cases in which
///   [`calibrate_hand_eye`] returns it.
pub fn calibrate_robot_world_hand_eye(
    r_world2cam: &[Matrix3<f64>],
    t_world2cam: &[Vector3<f64>],
    r_base2gripper: &[Matrix3<f64>],
    t_base2gripper: &[Vector3<f64>],
    method: RobotWorldHandEyeMethod,
) -> Option<(Matrix3<f64>, Vector3<f64>, Matrix3<f64>, Vector3<f64>)> {
    let cameras = poses(r_world2cam, t_world2cam)?;
    let grippers = poses(r_base2gripper, t_base2gripper)?;
    if cameras.len() != grippers.len() {
        return None;
    }
    // Eliminating X leaves (A_j·A_i⁻¹)·Z = Z·(B_j·B_i⁻¹), which only fixes Z, and
    // with it X, under the condition that `relative_motions` checks.
    relative_motions(cameras.len(), |i, j| {
        (
            compose(&cameras[j], &inverse(&cameras[i])),
            compose(&grippers[j], &inverse(&grippers[i])),
        )
    })?;
    let ((rx, tx), (rz, tz)) = match method {
        RobotWorldHandEyeMethod::Shah => shah(&cameras, &grippers)?,
        RobotWorldHandEyeMethod::Li => li(&cameras, &grippers)?,
    };
    (is_finite(&rx) && is_finite(&tx) && is_finite(&rz) && is_finite(&tz))
        .then_some((rx, tx, rz, tz))
}

/// `None` for fewer than three poses, uneven lengths, or a value that is not
/// finite. The eigenvalue and singular value iterations below would not end on
/// a NaN.
fn poses(rotations: &[Matrix3<f64>], translations: &[Vector3<f64>]) -> Option<Vec<Pose>> {
    if rotations.len() < 3
        || rotations.len() != translations.len()
        || !rotations.iter().all(is_finite)
        || !translations.iter().all(is_finite)
    {
        return None;
    }
    Some(
        rotations
            .iter()
            .copied()
            .zip(translations.iter().copied())
            .collect(),
    )
}

fn is_finite<const R: usize, const C: usize>(m: &SMatrix<f64, R, C>) -> bool {
    m.iter().all(|v| v.is_finite())
}

fn compose(a: &Pose, b: &Pose) -> Pose {
    (a.0 * b.0, a.0 * b.1 + a.1)
}

fn inverse(a: &Pose) -> Pose {
    let r = a.0.transpose();
    (r, -(r * a.1))
}

/// A gripper motion A and the camera motion B with A·X = X·B.
struct Motion {
    a: Pose,
    b: Pose,
    /// Rotations as quaternions, with the signs that make `qa * qx = qx * qb`.
    qa: Quaternion<f64>,
    qb: Quaternion<f64>,
}

/// The motions between all pairs of `n` views, and the rotation of X by the
/// method of Horaud and Dornaika, which matching the signs yields on the way.
///
/// `None` unless the motions turn about at least two different axes.
fn relative_motions(
    n: usize,
    motion: impl Fn(usize, usize) -> (Pose, Pose),
) -> Option<(Vec<Motion>, Matrix3<f64>)> {
    let mut motions = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = motion(i, j);
            motions.push(Motion {
                qa: quaternion(&a.0),
                qb: quaternion(&b.0),
                a,
                b,
            });
        }
    }
    if !turn_about_two_axes(motions.iter(), 1e-12) {
        return None;
    }

    // `q` and `-q` are the same rotation, but `qa * qx = qx * qb` holds only when
    // both carry matching signs. The scalar parts of `qa` and `qb` are equal, so
    // `w >= 0` on both sides matches them, except close to half a turn: there `w`
    // is close to zero and noise alone can give the two sides opposite signs. So
    // take the signs of those pairs from the solution, and solve again until none
    // changes.
    let mut qx = horaud(&motions)?;
    for _ in 0..10 {
        let mut changed = false;
        for m in &mut motions {
            if (m.qa * qx).dot(&(qx * m.qb)) < 0.0 {
                m.qb = -m.qb;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        qx = horaud(&motions)?;
    }
    Some((motions, rotation_matrix(qx)))
}

/// Whether the rotations of both sides have at least two different axes. The
/// second largest eigenvalue of the axes' scatter must exceed `least` times the
/// largest.
fn turn_about_two_axes<'a>(motions: impl Iterator<Item = &'a Motion> + Clone, least: f64) -> bool {
    [|m: &Motion| m.qa, |m: &Motion| m.qb]
        .into_iter()
        .all(|side| {
            let spread: Matrix3<f64> = motions
                .clone()
                .map(|m| side(m).imag())
                .map(|v| v * v.transpose())
                .sum();
            let Some((mut values, _)) = eigen(&spread) else {
                return false;
            };
            values.as_mut_slice().sort_by(f64::total_cmp);
            // Squares of sin(angle / 2). Rounding leaves about 1e-32.
            values[1] >= 1e-20 && values[1] >= least * values[2]
        })
}

/// The quaternion of a rotation, with a scalar part that is not negative.
fn quaternion(r: &Matrix3<f64>) -> Quaternion<f64> {
    let q =
        UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(*r)).into_inner();
    if q.w < 0.0 { -q } else { q }
}

fn rotation_matrix(q: Quaternion<f64>) -> Matrix3<f64> {
    UnitQuaternion::from_quaternion(q)
        .to_rotation_matrix()
        .into_inner()
}

/// Eigenvalues, in no particular order, and eigenvectors of a symmetric matrix.
fn eigen<const N: usize>(m: &SMatrix<f64, N, N>) -> Option<(SVector<f64, N>, SMatrix<f64, N, N>)> {
    // Squaring can overflow, and the iteration would not end.
    if !is_finite(m) {
        return None;
    }
    let e = nalgebra::SymmetricEigen::new(DMatrix::from_column_slice(N, N, m.as_slice()));
    Some((
        SVector::from_column_slice(e.eigenvalues.as_slice()),
        SMatrix::from_column_slice(e.eigenvectors.as_slice()),
    ))
}

/// The `x` that minimises `|a x - b|`, and the ratio of the smallest to the
/// largest singular value of `a`. `None` if `a` does not have full column rank.
fn least_squares<const N: usize>(
    a: DMatrix<f64>,
    b: &DVector<f64>,
) -> Option<(SVector<f64, N>, f64)> {
    if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
        return None;
    }
    let svd = a.svd(true, true);
    let ratio = svd.singular_values.min() / svd.singular_values.max();
    // Also refuses the NaN of a matrix of zeros.
    if ratio.is_nan() || ratio <= 1e-12 {
        return None;
    }
    let x = svd.solve(b, 0.0).ok()?;
    Some((SVector::from_column_slice(x.as_slice()), ratio))
}

/// The rotation nearest to a multiple of `m`, which may be negative.
fn nearest_rotation(m: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    if !is_finite(m) {
        return None;
    }
    let svd = (m * m.determinant().signum()).svd(true, true);
    let (u, vt) = (svd.u?, svd.v_t?);
    let sign = (u * vt).determinant().signum();
    Some(u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, sign)) * vt)
}

/// `(R_A - I)·t = R_X·t_B - t_A` for all motions, in least squares.
fn with_translation(motions: &[Motion], r: Matrix3<f64>) -> Option<Pose> {
    translation(motions.iter(), &r).map(|t| (r, t))
}

fn translation<'a>(
    motions: impl ExactSizeIterator<Item = &'a Motion>,
    r: &Matrix3<f64>,
) -> Option<Vector3<f64>> {
    let mut a = DMatrix::zeros(3 * motions.len(), 3);
    let mut b = DVector::zeros(3 * motions.len());
    for (i, m) in motions.enumerate() {
        a.fixed_view_mut::<3, 3>(3 * i, 0)
            .copy_from(&(m.a.0 - Matrix3::identity()));
        b.fixed_rows_mut::<3>(3 * i).copy_from(&(r * m.b.1 - m.a.1));
    }
    least_squares(a, &b).map(|(t, _)| t)
}

fn tsai(motions: &[Motion]) -> Option<Pose> {
    let informative = |q: &Quaternion<f64>| (0.3..=1.7).contains(&(2.0 * q.imag().norm()));
    let mut used: Vec<&Motion> = motions
        .iter()
        .filter(|m| informative(&m.qa) && informative(&m.qb))
        .collect();
    // The limit is above what noise of a degree adds to turns about one axis.
    if !turn_about_two_axes(used.iter().copied(), 1e-3) {
        used = motions.iter().collect();
    }

    // The unknown is tan(angle / 2) times the axis of X, infinite at half a turn.
    // Turn the camera by half a turn about one of its axes first if that is close.
    let solve = |turn: Matrix3<f64>| {
        let mut a = DMatrix::zeros(3 * used.len(), 3);
        let mut b = DVector::zeros(3 * used.len());
        for (i, m) in used.iter().enumerate() {
            let (pa, pb) = (2.0 * m.qa.imag(), 2.0 * (turn * m.qb.imag()));
            a.fixed_view_mut::<3, 3>(3 * i, 0)
                .copy_from(&(pa + pb).cross_matrix());
            b.fixed_rows_mut::<3>(3 * i).copy_from(&(pb - pa));
        }
        let (p, ratio) = least_squares::<3>(a, &b)?;
        let q = Quaternion::from_parts(1.0, p);
        Some((rotation_matrix(q) * turn, ratio))
    };
    let r = match solve(Matrix3::identity()) {
        Some((r, ratio)) if ratio > 1e-3 => r,
        first => {
            let turned = [
                Vector3::new(1.0, -1.0, -1.0),
                Vector3::new(-1.0, 1.0, -1.0),
                Vector3::new(-1.0, -1.0, 1.0),
            ]
            .into_iter()
            .filter_map(|d| solve(Matrix3::from_diagonal(&d)));
            first
                .into_iter()
                .chain(turned)
                .max_by(|a, b| a.1.total_cmp(&b.1))?
                .0
        }
    };
    let t = translation(used.iter().copied(), &r)?;
    Some((r, t))
}

/// The rotation that best turns the rotation vectors of B into those of A.
fn park(motions: &[Motion]) -> Option<Matrix3<f64>> {
    let vector = |q: &Quaternion<f64>| {
        let v = q.imag();
        let sine = v.norm();
        if sine > 0.0 {
            v * (2.0 * sine.atan2(q.w) / sine)
        } else {
            v
        }
    };
    let m: Matrix3<f64> = motions
        .iter()
        .map(|m| vector(&m.qa) * vector(&m.qb).transpose())
        .sum();
    if !is_finite(&m) {
        return None;
    }
    let svd = m.svd(true, true);
    let (u, vt) = (svd.u?, svd.v_t?);
    let sign = (u * vt).determinant().signum();
    Some(u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, sign)) * vt)
}

/// The unit `x` with the smallest sum of `|qa * x - x * qb|²`.
fn horaud(motions: &[Motion]) -> Option<Quaternion<f64>> {
    let mut gram = Matrix4::zeros();
    for Motion { qa, qb, .. } in motions {
        // Columns are the images of the units i, j, k and 1, as `coords` orders
        // them.
        let d = Matrix4::from_columns(&[0, 1, 2, 3].map(|c| {
            let unit = Quaternion::from_vector(Vector4::ith(c, 1.0));
            (qa * unit - unit * qb).coords
        }));
        gram += d.transpose() * d;
    }
    let (values, vectors) = eigen(&gram)?;
    Some(Quaternion::from_vector(
        vectors.column(values.imin()).into(),
    ))
}

/// Rows of the linear system for `R_X` in row-major order, then `t_X`.
fn andreff(motions: &[Motion]) -> Option<Pose> {
    let mut a = DMatrix::zeros(12 * motions.len(), 12);
    let mut b = DVector::zeros(12 * motions.len());
    for (i, m) in motions.iter().enumerate() {
        let at = 12 * i;
        a.view_mut((at, 0), (9, 9))
            .copy_from(&(SMatrix::<f64, 9, 9>::identity() - m.a.0.kronecker(&m.b.0)));
        a.view_mut((at + 9, 0), (3, 9))
            .copy_from(&Matrix3::identity().kronecker(&m.b.1.transpose()));
        a.view_mut((at + 9, 9), (3, 3))
            .copy_from(&(Matrix3::identity() - m.a.0));
        b.fixed_rows_mut::<3>(at + 9).copy_from(&m.a.1);
    }
    let (x, _) = least_squares::<12>(a, &b)?;
    let r = Matrix3::from_row_slice(&x.as_slice()[..9]);
    Some((nearest_rotation(&r)?, x.fixed_rows::<3>(9).into()))
}

fn daniilidis(motions: &[Motion]) -> Option<Pose> {
    // Dual part of the dual quaternion `q + e q'` of a pose.
    let dual = |t: &Vector3<f64>, q: &Quaternion<f64>| Quaternion::from_imag(*t) * q * 0.5;

    // Scalar and vector part of `q`, then of `q'`.
    let mut gram = SMatrix::<f64, 8, 8>::zeros();
    for m in motions {
        let (a, b) = (m.qa.imag(), m.qb.imag());
        let (da, db) = (dual(&m.a.1, &m.qa).imag(), dual(&m.b.1, &m.qb).imag());
        let mut rows = SMatrix::<f64, 6, 8>::zeros();
        for (row, column, difference, sum) in [
            (0, 0, a - b, a + b),
            (3, 0, da - db, da + db),
            (3, 4, a - b, a + b),
        ] {
            rows.fixed_view_mut::<3, 1>(row, column)
                .copy_from(&difference);
            rows.fixed_view_mut::<3, 3>(row, column + 1)
                .copy_from(&sum.cross_matrix());
        }
        gram += rows.transpose() * rows;
    }
    let (values, vectors) = eigen(&gram)?;
    let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));

    // The solution is the mix of the two null vectors with `q · q' = 0` and
    // `|q| = 1`. The first is a quadratic form in the two weights with two roots;
    // the other root has `q = 0`.
    let null = |i: usize| -> (Vector4<f64>, Vector4<f64>) {
        let v = vectors.column(order[i]);
        (v.fixed_rows::<4>(0).into(), v.fixed_rows::<4>(4).into())
    };
    let ((u1, v1), (u2, v2)) = (null(0), null(1));
    let (a, b, c) = (u1.dot(&v1), u1.dot(&v2) + u2.dot(&v1), u2.dot(&v2));
    // Noise can make the discriminant negative where the roots nearly meet.
    let root = -0.5 * (b + (b * b - 4.0 * a * c).max(0.0).sqrt().copysign(b));
    let (q, dual) = [(root, a), (c, root)]
        .into_iter()
        .filter_map(|(x, y)| {
            let weight = x.hypot(y);
            (weight > 0.0).then(|| ((u1 * x + u2 * y) / weight, (v1 * x + v2 * y) / weight))
        })
        .max_by(|a, b| a.0.norm().total_cmp(&b.0.norm()))?;
    let norm = q.norm();
    if norm <= 1e-9 {
        return None;
    }
    let as_quaternion = |v: Vector4<f64>| Quaternion::new(v[0], v[1], v[2], v[3]) / norm;
    let (q, dual) = (as_quaternion(q), as_quaternion(dual));
    Some((rotation_matrix(q), (dual * q.conjugate() * 2.0).imag()))
}

fn shah(cameras: &[Pose], grippers: &[Pose]) -> Option<(Pose, Pose)> {
    // The rotations are the largest singular vectors, column by column.
    let sum: SMatrix<f64, 9, 9> = cameras
        .iter()
        .zip(grippers)
        .map(|(a, b)| b.0.kronecker(&a.0))
        .sum();
    if !is_finite(&sum) {
        return None;
    }
    let svd = DMatrix::from_column_slice(9, 9, sum.as_slice()).svd(true, true);
    let (u, vt) = (svd.u?, svd.v_t?);
    let largest = svd.singular_values.imax();
    let rx = nearest_rotation(&Matrix3::from_iterator(vt.row(largest).iter().copied()))?;
    let rz = nearest_rotation(&Matrix3::from_iterator(u.column(largest).iter().copied()))?;

    let mut a = DMatrix::zeros(3 * cameras.len(), 6);
    let mut b = DVector::zeros(3 * cameras.len());
    for (i, (camera, gripper)) in cameras.iter().zip(grippers).enumerate() {
        a.fixed_view_mut::<3, 3>(3 * i, 0).copy_from(&-camera.0);
        a.fixed_view_mut::<3, 3>(3 * i, 3)
            .copy_from(&Matrix3::identity());
        b.fixed_rows_mut::<3>(3 * i)
            .copy_from(&(camera.1 - rz * gripper.1));
    }
    let (t, _) = least_squares::<6>(a, &b)?;
    Some((
        (rx, t.fixed_rows::<3>(0).into()),
        (rz, t.fixed_rows::<3>(3).into()),
    ))
}

/// Unknowns: `R_X` and `R_Z` in row-major order, `t_X`, `t_Z`.
fn li(cameras: &[Pose], grippers: &[Pose]) -> Option<(Pose, Pose)> {
    let one = Matrix3::<f64>::identity();
    let mut a = DMatrix::zeros(12 * cameras.len(), 24);
    let mut b = DVector::zeros(12 * cameras.len());
    for (i, (camera, gripper)) in cameras.iter().zip(grippers).enumerate() {
        let at = 12 * i;
        a.view_mut((at, 0), (9, 9))
            .copy_from(&camera.0.kronecker(&one));
        a.view_mut((at, 9), (9, 9))
            .copy_from(&(-one).kronecker(&gripper.0.transpose()));
        a.view_mut((at + 9, 9), (3, 9))
            .copy_from(&one.kronecker(&gripper.1.transpose()));
        a.view_mut((at + 9, 18), (3, 3)).copy_from(&-camera.0);
        a.view_mut((at + 9, 21), (3, 3)).copy_from(&one);
        b.fixed_rows_mut::<3>(at + 9).copy_from(&camera.1);
    }
    let (x, _) = least_squares::<24>(a, &b)?;
    let rotation =
        |at: usize| nearest_rotation(&Matrix3::from_row_slice(&x.as_slice()[at..at + 9]));
    Some((
        (rotation(0)?, x.fixed_rows::<3>(18).into()),
        (rotation(9)?, x.fixed_rows::<3>(21).into()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Rotation3;

    /// Axis-angle length of a rotation, used to state a metric rotation error.
    ///
    /// Test-only helper. It lived at module scope but was referenced *only* from
    /// this `#[cfg(test)]` module, so a non-test build reported it as dead code
    /// (`warning: function rotation_vector_from_matrix is never used` on the
    /// lib target) even though the lib itself is what the tests exercise. Gating
    /// it on the same condition that has a use makes that warning describe the
    /// truth instead of the test harness.
    fn rotation_vector_from_matrix(r: &Matrix3<f64>) -> Vector3<f64> {
        let trace = r[(0, 0)] + r[(1, 1)] + r[(2, 2)];
        let angle = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
        let denom = 2.0 * angle.sin();
        if denom.abs() < 1e-10 {
            return Vector3::zeros();
        }
        Vector3::new(
            (r[(2, 1)] - r[(1, 2)]) / denom * angle,
            (r[(0, 2)] - r[(2, 0)]) / denom * angle,
            (r[(1, 0)] - r[(0, 1)]) / denom * angle,
        )
    }

    /// Deterministic pseudo-random generator for reproducible tests.
    struct Lcg(u64);
    impl Lcg {
        fn next_f64(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 33) as f64 / (u32::MAX >> 1) as f64) - 1.0
        }
        fn rotation(&mut self, max_angle: f64) -> Matrix3<f64> {
            let axis = Vector3::new(self.next_f64(), self.next_f64(), self.next_f64());
            if axis.norm() < 1e-6 {
                return Matrix3::identity();
            }
            let angle = self.next_f64() * max_angle;
            Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(axis), angle).into_inner()
        }
    }

    #[test]
    fn test_hand_eye_recovers_ground_truth() {
        let mut rng = Lcg(42);
        // Ground truth: X = cam2gripper
        let x_true_rot = rng.rotation(1.2);
        let x_true_t = Vector3::new(0.05, -0.02, 0.10);

        // Fixed base→target transform
        let b2t = (rng.rotation(1.0), Vector3::new(0.5, 0.1, 0.8));

        let n = 8;
        let mut r_g2b = Vec::new();
        let mut t_g2b = Vec::new();
        let mut r_t2c = Vec::new();
        let mut t_t2c = Vec::new();

        for _ in 0..n {
            let g = (
                rng.rotation(1.5),
                Vector3::new(rng.next_f64(), rng.next_f64(), rng.next_f64()),
            );
            // H_b2t = G⁻¹ X ⇒ T = target2cam = (b2t⁻¹ G X)⁻¹ = X⁻¹ G⁻¹ b2t
            let g_inv_rot = g.0.transpose();
            let g_inv_t = -(g_inv_rot * g.1);
            // X⁻¹:
            let x_inv_rot = x_true_rot.transpose();
            let x_inv_t = -(x_inv_rot * x_true_t);
            // M = X⁻¹ · G⁻¹ · b2t  (this is target2cam)
            let m1_rot = x_inv_rot * g_inv_rot;
            let m1_t = x_inv_t + x_inv_rot * g_inv_t;
            let m_rot = m1_rot * b2t.0;
            let m_t = m1_t + m1_rot * b2t.1;
            // Invert M to get the expected T = target2cam? No — M IS target2cam by construction.
            r_g2b.push(g.0);
            t_g2b.push(g.1);
            r_t2c.push(m_rot);
            t_t2c.push(m_t);
        }

        let (r_x, t_x) = calibrate_hand_eye(&r_g2b, &t_g2b, &r_t2c, &t_t2c, HandEyeMethod::Tsai)
            .expect("hand-eye should converge on synthetic data");

        // Compare up to sign of relative motion ambiguity: check A·X ≈ X·B residual
        // and closeness to ground truth.
        let rot_err = rotation_vector_from_matrix(&(x_true_rot.transpose() * r_x)).norm();
        assert!(rot_err < 1e-3, "rotation error too large: {}", rot_err);
        assert!(
            (t_x - x_true_t).norm() < 1e-3,
            "translation error too large: {} vs {:?}",
            (t_x - x_true_t).norm(),
            t_x
        );
    }

    #[test]
    fn test_robot_world_recovers_ground_truth() {
        let mut rng = Lcg(7);
        let x_true_rot = rng.rotation(1.0); // base2world
        let x_true_t = Vector3::new(0.3, 0.0, -0.1);
        let z_true_rot = rng.rotation(1.0); // gripper2cam
        let z_true_t = Vector3::new(-0.02, 0.04, 0.06);

        let n = 8;
        let mut r_w2c = Vec::new();
        let mut t_w2c = Vec::new();
        let mut r_b2g = Vec::new();
        let mut t_b2g = Vec::new();

        for _ in 0..n {
            // Random consistent pair: choose B_i (base2gripper) freely, then
            // A_i = Z · B_i · X⁻¹
            let b = (
                rng.rotation(1.4),
                Vector3::new(rng.next_f64(), rng.next_f64(), rng.next_f64()),
            );
            let x_inv_rot = x_true_rot.transpose();
            let x_inv_t = -(x_inv_rot * x_true_t);
            let m1_rot = z_true_rot * b.0;
            let m1_t = z_true_t + z_true_rot * b.1;
            r_w2c.push(m1_rot * x_inv_rot);
            t_w2c.push(m1_t + m1_rot * x_inv_t);
            r_b2g.push(b.0);
            t_b2g.push(b.1);
        }

        let (rx, tx, rz, tz) = calibrate_robot_world_hand_eye(
            &r_w2c,
            &t_w2c,
            &r_b2g,
            &t_b2g,
            RobotWorldHandEyeMethod::Shah,
        )
        .expect("robot-world hand-eye should converge");

        assert!(
            rotation_vector_from_matrix(&(x_true_rot.transpose() * rx)).norm() < 1e-3,
            "X rotation mismatch"
        );
        assert!((tx - x_true_t).norm() < 1e-3, "X translation mismatch");
        assert!(
            rotation_vector_from_matrix(&(z_true_rot.transpose() * rz)).norm() < 1e-3,
            "Z rotation mismatch"
        );
        assert!((tz - z_true_t).norm() < 1e-3, "Z translation mismatch");
    }
}
