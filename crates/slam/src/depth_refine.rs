//! Solving the dense point-to-plane step that refines an RGB-D pose.

use nalgebra::{Matrix3, Matrix6, Vector3, Vector6};

/// Pairs closer than this are aligned, in metres.
pub(crate) const MAX_PAIR_DISTANCE: f64 = 0.05;
/// Greatest angle between two surfaces that are aligned.
pub(crate) const MAX_PAIR_ANGLE_DEG: f64 = 30.0;
/// Fewer pairs than this fraction of the pixels say more about noise at the
/// edges of the depth image than about the motion.
const MIN_PAIR_FRACTION: f64 = 0.01;
/// A direction with less than this fraction of the information of the best one
/// is undetermined: along a plane, or about its normal. The noise of the depth
/// would be amplified 30 times in it.
const MIN_INFORMATION: f64 = 1e-3;

/// A solved step: a rotation by `omega` and a shift by `translation`, applied on
/// the left of the transform the system was linearised at.
#[derive(Debug)]
pub(crate) struct Step {
    pub translation: Vector3<f64>,
    pub omega: Vector3<f64>,
    pub pairs: usize,
    /// How many of the six directions of motion were determined.
    pub directions: usize,
}

/// Solve `jtj * x = -jtr` for the rows `[n, p x n]` of unit normals `n`, where
/// the pairs determine it. An undetermined direction gets no motion: with one
/// plane in view, sliding along it and turning about its normal stay as they
/// were. A plain inverse amplifies rounding there, by 1e9 and more.
///
/// `Err` if there is no step to trust.
pub(crate) fn solve(jtj: &Matrix6<f64>, jtr: &Vector6<f64>, pixels: usize) -> Result<Step, String> {
    if !jtj.iter().chain(jtr.iter()).all(|v| v.is_finite()) {
        return Err("the normal equations are not finite".into());
    }
    // Unit normals, so this is their number.
    let normals = jtj.fixed_view::<3, 3>(0, 0).into_owned();
    let pairs = normals.trace();
    if pairs < (MIN_PAIR_FRACTION * pixels as f64).max(1.0) {
        return Err(format!(
            "only {pairs:.0} of {pixels} pixels match the depth of the last frame"
        ));
    }

    // About the camera, turning and sliding move distant points alike. They are
    // compared about the point `c` that makes the sum of |(p - c) x n|^2 least:
    //   (N I - sum n n^T) c = sum n x (p x n)
    let moments = jtj.fixed_view::<3, 3>(0, 3);
    let rhs = Vector3::new(
        moments[(1, 2)] - moments[(2, 1)],
        moments[(2, 0)] - moments[(0, 2)],
        moments[(0, 1)] - moments[(1, 0)],
    );
    let centre =
        (Matrix3::identity() * pairs - normals).pseudo_inverse(MIN_INFORMATION * pairs)? * rhs;
    let mut to_centre = Matrix6::identity();
    to_centre
        .fixed_view_mut::<3, 3>(3, 0)
        .copy_from(&-centre.cross_matrix());
    let local = to_centre * jtj * to_centre.transpose();
    // ... and with angles in units of the lever arm, which makes both lengths.
    let lever = (local.fixed_view::<3, 3>(3, 3).trace().max(0.0) / pairs).sqrt();
    let inverse_lever = if lever > 0.0 { lever.recip() } else { 1.0 };
    let scale = Vector6::from_fn(|i, _| if i < 3 { 1.0 } else { inverse_lever });

    let eigen = local
        .component_mul(&(scale * scale.transpose()))
        .symmetric_eigen();
    let least = MIN_INFORMATION * eigen.eigenvalues.max();
    let gradient = eigen.eigenvectors.transpose() * (to_centre * jtr).component_mul(&scale);
    let along = gradient.zip_map(
        &eigen.eigenvalues,
        |g, l| if l > least { -g / l } else { 0.0 },
    );
    // No pair is further apart, so a longer step is not one they ask for.
    let length = along.norm();
    if !(length <= MAX_PAIR_DISTANCE) {
        return Err(format!(
            "the step of {length:.3} m is longer than the distance between the paired points"
        ));
    }

    let twist = (eigen.eigenvectors * along).component_mul(&scale);
    let omega = twist.fixed_rows::<3>(3).into_owned();
    let turned = nalgebra::Rotation3::from_scaled_axis(omega) * centre;
    Ok(Step {
        translation: twist.fixed_rows::<3>(0) + centre - turned,
        omega,
        pairs: pairs.round() as usize,
        directions: eigen.eigenvalues.iter().filter(|l| **l > least).count(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of points on `planes` (normal, offset), each moved by `shift`.
    fn system(planes: &[([f64; 3], f64)], shift: Vector3<f64>) -> (Matrix6<f64>, Vector6<f64>) {
        let (mut jtj, mut jtr) = (Matrix6::zeros(), Vector6::zeros());
        for &(n, d) in planes {
            let n = Vector3::from(n).normalize();
            let u = n.cross(&Vector3::new(0.3, 1.0, 0.2)).normalize();
            let v = n.cross(&u);
            for i in 0..400 {
                let (a, b) = ((i % 20) as f64 / 10.0 - 0.9, (i / 20) as f64 / 10.0 - 0.8);
                let p = n * d + u * a + v * b + shift;
                let lever = p.cross(&n);
                let j = Vector6::new(n.x, n.y, n.z, lever.x, lever.y, lever.z);
                jtj += j * j.transpose();
                jtr += j * n.dot(&shift);
            }
        }
        // The kernels return f32.
        (jtj.cast::<f32>().cast(), jtr.cast::<f32>().cast())
    }

    #[test]
    fn three_planes_determine_everything() {
        let planes = [
            ([0.2, 0.1, 1.0], 3.0),
            ([0.0, 1.0, 0.1], 0.8),
            ([1.0, 0.0, -0.3], 1.5),
        ];
        let shift = Vector3::new(0.01, -0.02, 0.015);
        let (jtj, jtr) = system(&planes, shift);
        let step = solve(&jtj, &jtr, 1200).unwrap();
        assert_eq!((step.pairs, step.directions), (1200, 6));
        assert!((step.translation + shift).norm() < 1e-6, "{step:?}");
        assert!(step.omega.norm() < 1e-6, "{step:?}");
    }

    /// A tilted plane: the inverse of the rounded matrix exists, and is noise.
    #[test]
    fn one_plane_moves_along_its_normal_only() {
        let normal = Vector3::new(0.2, 0.1, 1.0).normalize();
        let shift = Vector3::new(0.01, -0.02, 0.015);
        let (jtj, jtr) = system(&[([0.2, 0.1, 1.0], 3.0)], shift);
        let step = solve(&jtj, &jtr, 400).unwrap();
        assert_eq!(step.directions, 3);
        let expected = -normal * normal.dot(&shift);
        assert!((step.translation - expected).norm() < 1e-6, "{step:?}");
        assert!(step.omega.norm() < 1e-6, "{step:?}");
    }

    #[test]
    fn a_step_that_means_nothing_is_an_error() {
        let zero = (Matrix6::zeros(), Vector6::zeros());
        assert!(solve(&zero.0, &zero.1, 0).is_err());
        assert!(solve(&zero.0, &zero.1, 100).is_err());
        let (jtj, jtr) = system(&[([0.0, 0.0, 1.0], 2.0)], Vector3::z() * 0.01);
        assert!(solve(&jtj, &jtr, 400).is_ok());
        assert!(solve(&jtj, &jtr, 100_000).is_err(), "too few pairs");
        assert!(solve(&jtj, &(jtr * 100.0), 400).is_err(), "too long");
        assert!(solve(&(jtj * f64::NAN), &jtr, 400).is_err());
        assert!(solve(&jtj, &(jtr * f64::INFINITY), 400).is_err());
    }

    /// One pair fixes one direction; the others do not move.
    #[test]
    fn one_pair() {
        let j = Vector6::new(0.0, 0.0, 1.0, 0.5, -0.5, 0.0);
        let step = solve(&(j * j.transpose()), &(j * 0.01), 1).unwrap();
        assert_eq!((step.pairs, step.directions), (1, 1));
        assert!(
            (step.translation - Vector3::z() * -0.01).norm() < 1e-9,
            "{step:?}"
        );
        assert!(step.omega.norm() < 1e-9, "{step:?}");
    }
}
