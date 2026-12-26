use nalgebra::{
    Isometry3, Matrix4, Matrix6, Point3, Translation3, UnitQuaternion, Vector3, Vector6,
};
use rayon::prelude::*;

/// Eigenvalues of the normal equations below this fraction of the largest count
/// as zero. The normals are f32, so a direction that nothing determines (sliding
/// along a plane) shows up as the square of f32 rounding, about 1e-14.
const RCOND: f64 = 1e-10;

/// [`RCOND`], or more where the f32 coordinates are too coarse for it.
///
/// Points at distance `c` from the origin are rounded by up to `c * 2^-24`. In
/// units of the radius that is the error of a lever arm, and its square is what
/// an undetermined turn shows up as: 1e-7 for a pipe of 1 m, 5 km away. The
/// factor 4 is a margin.
fn rcond(centre: &Vector3<f64>, radius: f64) -> f64 {
    let rounding = f64::from(f32::EPSILON) * centre.amax() / radius;
    RCOND.max(4.0 * rounding * rounding)
}

/// Simple ICP point-to-plane registration.
///
/// Motions that the pairs do not determine are not made: on a plane the source
/// moves along the normal and tilts, but neither slides nor spins.
///
/// For full-featured ICP (multi-scale, robust kernels, colored),
/// use the `cv-registration` crate instead.
///
/// # Errors
///
/// Empty input, a normal missing or too many, or fewer than 6 pairs within
/// `max_dist`.
pub fn icp_point_to_plane(
    source: &[Point3<f32>],
    target: &[Point3<f32>],
    target_normals: &[Vector3<f32>],
    max_dist: f32,
    max_iters: usize,
) -> Result<Matrix4<f32>, String> {
    use crate::spatial::KDTree;

    if target.is_empty() || source.is_empty() || target_normals.len() != target.len() {
        return Err("Invalid input sizes".to_string());
    }

    let mut items: Vec<(Point3<f32>, usize)> =
        target.iter().copied().zip(0..target.len()).collect();
    let tree = KDTree::build(&mut items);
    let max_dist_sq = max_dist * max_dist;

    // The equations are set up about the centre of the source and in units of
    // its radius. About the world origin a cloud 500 m away has nearly equal
    // columns for turning and for sliding, and the squares in J^T J lose what
    // tells them apart.
    let (centre, radius) = centre_and_radius(source);
    let rcond = rcond(&centre, radius);
    let to_centre = Translation3::from(-centre);
    // World to the centred frame, after the motion found so far.
    let mut pose = Isometry3::from_parts(to_centre, UnitQuaternion::identity());

    for _ in 0..max_iters {
        // One row per pair: the lever arm and the normal, and the distance to
        // the plane. In chunks of fixed size, so that the sums do not depend on
        // the number of threads.
        let partial: Vec<(Matrix6<f64>, Vector6<f64>, usize)> = source
            .par_chunks(4096)
            .map(|chunk| {
                let mut sums = (Matrix6::zeros(), Vector6::zeros(), 0);
                for sp in chunk {
                    let p = pose * sp.cast::<f64>();
                    let query = (p + centre).cast::<f32>();
                    let Some((closest, idx, _)) = tree
                        .nearest_neighbor(&query)
                        .filter(|&(_, _, dist_sq)| dist_sq <= max_dist_sq)
                    else {
                        continue;
                    };
                    let n = target_normals[idx].cast::<f64>();
                    if !n.iter().all(|c| c.is_finite()) {
                        continue;
                    }
                    let d = p.coords - (closest.coords.cast::<f64>() - centre);
                    let turn = p.coords.cross(&n) / radius;
                    let row = Vector6::new(turn.x, turn.y, turn.z, n.x, n.y, n.z);
                    sums.0 += row * row.transpose();
                    sums.1 -= row * n.dot(&d);
                    sums.2 += 1;
                }
                sums
            })
            .collect();
        let (ata, atb, n_corr) = partial
            .into_iter()
            .reduce(|a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
            .unwrap_or_default();

        if n_corr < 6 {
            return Err(format!("Too few correspondences: {n_corr}"));
        }

        let x = solve_determined(&ata, &atb, rcond).ok_or("Failed to solve ICP linear system")?;
        let turn = x.fixed_rows::<3>(0) / radius;
        let slide = x.fixed_rows::<3>(3).into_owned();

        // A **proper** rotation, not a first-order linearisation.
        //
        // The previous code built the rotation block directly from the twist as
        //
        //     inc[0][1] = -g;  inc[0][2] =  b;
        //     inc[1][0] =  g;  inc[1][2] = -a;
        //     inc[2][0] = -b;  inc[2][1] =  a;
        //
        // which is exactly `[omega]_x` — the matrix exponential only to first
        // order in the increment. The composed result is therefore **not a
        // rotation**, and it was handed to the caller as a pose:
        //
        //     det(R) - 1                         = 2.878e-03
        //     |R[0][1] + R[1][0]| (should be 0)   = 2.215e-05
        //
        // Found by the Open3D parity harness (`parity/parity_open3d.py`); this
        // path had no test exercising it.
        //
        // The twist is `(a, b, g)` in the xyz order in which the Jacobian's
        // `p x n` rows are built. A first fix packed `(g, b, a)` - x and z
        // swapped. The result was still a *valid* rotation (det 1, orthogonal),
        // so every rotation-ness property held, but the rotation was in the
        // wrong plane: `icp_point_to_plane` landed 5.234e-02 from the ground
        // truth where Open3D's `registration_icp` reached 9.378e-06 on the same
        // clouds. Only a pose assertion catches this, not a shape one.
        let step = Isometry3::new(slide, turn);
        pose = step * pose;

        // Convergence check
        if x.norm() < 1e-6 * radius {
            break;
        }
    }

    let motion = to_centre.inverse() * pose;
    Ok(motion.to_homogeneous().cast())
}

/// The mean of the finite points and their RMS distance from it, 1 if that is 0.
fn centre_and_radius(points: &[Point3<f32>]) -> (Vector3<f64>, f64) {
    let finite = || {
        points
            .iter()
            .map(|p| p.coords.cast::<f64>())
            .filter(|p| p.iter().all(|c| c.is_finite()))
    };
    let n = finite().count().max(1) as f64;
    let centre = finite().sum::<Vector3<f64>>() / n;
    let radius = (finite().map(|p| (p - centre).norm_squared()).sum::<f64>() / n).sqrt();
    (centre, if radius > 0.0 { radius } else { 1.0 })
}

/// The smallest solution of `ata * x = atb` in the directions that `ata`
/// determines, those with an eigenvalue above `rcond` times the largest, and
/// zero in the others. `None` if it determines none.
///
/// An LU decomposition only notices a singular matrix when rounding leaves it
/// exactly singular. For a level plane that was the case and an error; for a
/// tilted one the step was rounding noise divided by rounding noise, degrees
/// and decimetres along the plane.
fn solve_determined(ata: &Matrix6<f64>, atb: &Vector6<f64>, rcond: f64) -> Option<Vector6<f64>> {
    let eigen = ata.symmetric_eigen();
    let largest = eigen.eigenvalues.max();
    if largest.is_nan() || largest <= 0.0 {
        return None;
    }
    let along = eigen.eigenvectors.transpose() * atb;
    let solved = along.zip_map(&eigen.eigenvalues, |b, l| {
        if l > rcond * largest { b / l } else { 0.0 }
    });
    let x = eigen.eigenvectors * solved;
    x.iter().all(|v| v.is_finite()).then_some(x)
}
