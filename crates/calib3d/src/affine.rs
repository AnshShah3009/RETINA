//! Affine and similarity transforms between point sets, with outliers.

use crate::Result;
use crate::robust_fit::{Problem, UsacOptions, search};
use crate::usac::UsacResult;
use cv_core::Error;
use nalgebra::{
    Matrix2, Matrix2x3, Matrix3, Matrix3x4, Point2, Point3, Rotation3, SMatrix, SVector,
    Similarity3, UnitQuaternion, Vector2, Vector3,
};

/// The affine transform `[A | t]` that maps most of `from` onto `to`, as
/// `cv::estimateAffine2D` finds it. Needs three points that are not on a line.
///
/// # Errors
/// Fewer than three points, lists of different lengths, values that are not
/// finite, or only degenerate samples.
///
/// ```
/// use cv_calib3d::{UsacOptions, estimate_affine_2d};
/// use nalgebra::{Matrix2x3, Point2, Vector3};
///
/// let truth = Matrix2x3::new(1.2, 0.3, 5.0, -0.1, 0.9, -7.0);
/// let from: Vec<_> = (0..20).map(|i| Point2::new((i % 5) as f64 * 9.0, i as f64 * 4.0)).collect();
/// let mut to: Vec<_> =
///     from.iter().map(|p| Point2::from(truth * Vector3::new(p.x, p.y, 1.0))).collect();
/// to[3].x += 50.0;
/// let fit = estimate_affine_2d(&from, &to, &UsacOptions::new(1.0)).unwrap();
/// assert!((fit.model - truth).norm() < 1e-9);
/// assert_eq!((fit.inliers, fit.mask[3]), (19, false));
/// ```
pub fn estimate_affine_2d(
    from: &[Point2<f64>],
    to: &[Point2<f64>],
    options: &UsacOptions,
) -> Result<UsacResult<Matrix2x3<f64>>> {
    search(&General::new(from, to)?, options)
}

/// The rotation, uniform scale and translation that map most of `from` onto
/// `to`, as `cv::estimateAffinePartial2D` finds them. Needs two points.
///
/// # Errors
/// As [`estimate_affine_2d`], with two points instead of three.
///
/// ```
/// use cv_calib3d::{UsacOptions, estimate_affine_partial_2d};
/// use nalgebra::Point2;
///
/// let from = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [5.0, 5.0]].map(Point2::from);
/// // Twice as large, a quarter turn, moved by (3, 4), and one wrong point.
/// let to = [[3.0, 4.0], [3.0, 24.0], [-17.0, 4.0], [-17.0, 24.0], [80.0, 0.0]].map(Point2::from);
/// let fit = estimate_affine_partial_2d(&from, &to, &UsacOptions::new(0.5)).unwrap();
/// assert!((fit.model[(1, 0)] - 2.0).abs() < 1e-12);
/// assert_eq!(fit.mask, [true, true, true, true, false]);
/// ```
pub fn estimate_affine_partial_2d(
    from: &[Point2<f64>],
    to: &[Point2<f64>],
    options: &UsacOptions,
) -> Result<UsacResult<Matrix2x3<f64>>> {
    search(&Partial(General::new(from, to)?), options)
}

/// The affine transform `[A | t]` between 3-D points, as `cv::estimateAffine3D`
/// finds it. Needs four points that are not in a plane. The threshold is in the
/// units of `to`.
///
/// # Errors
/// As [`estimate_affine_2d`], with four points instead of three.
pub fn estimate_affine_3d(
    from: &[Point3<f64>],
    to: &[Point3<f64>],
    options: &UsacOptions,
) -> Result<UsacResult<Matrix3x4<f64>>> {
    search(&General::new(from, to)?, options)
}

/// The rotation, translation and, with `with_scale`, uniform scale between 3-D
/// points. Needs three points that are not on a line. The threshold is in the
/// units of `to`.
///
/// Aligns two reconstructions, or a reconstruction to surveyed points.
/// `cv::estimateAffine3D` without a threshold is [`fit_similarity_3d`]; OpenCV
/// has no robust version.
///
/// # Errors
/// As [`estimate_affine_2d`].
///
/// ```
/// use cv_calib3d::{UsacOptions, estimate_similarity_3d};
/// use nalgebra::{Point3, Similarity3, Vector3};
///
/// let truth = Similarity3::new(Vector3::new(1.0, 2.0, 3.0), Vector3::new(0.1, 0.5, -0.2), 2.5);
/// let from: Vec<_> =
///     (0..12).map(|i| Point3::new((i % 3) as f64, (i / 3) as f64, (i % 5) as f64)).collect();
/// let mut to: Vec<_> = from.iter().map(|p| truth * p).collect();
/// to[7].z += 9.0;
/// let fit = estimate_similarity_3d(&from, &to, true, &UsacOptions::new(0.1)).unwrap();
/// assert!((fit.model.scaling() - 2.5).abs() < 1e-12);
/// assert_eq!(fit.inliers, 11);
/// ```
pub fn estimate_similarity_3d(
    from: &[Point3<f64>],
    to: &[Point3<f64>],
    with_scale: bool,
    options: &UsacOptions,
) -> Result<UsacResult<Similarity3<f64>>> {
    let points = General::new(from, to)?;
    search(&Similar { points, with_scale }, options)
}

/// The least-squares rotation, translation and optional uniform scale between
/// 3-D points, all of them good (Umeyama 1991).
///
/// # Errors
/// Lists of different lengths, values that are not finite, or points on a line,
/// which leave the rotation about it open.
pub fn fit_similarity_3d(
    from: &[Point3<f64>],
    to: &[Point3<f64>],
    with_scale: bool,
) -> Result<Similarity3<f64>> {
    let points = General::new(from, to)?;
    let all: Vec<usize> = (0..from.len()).collect();
    Similar { points, with_scale }
        .fit(&all)
        .ok_or_else(|| Error::InvalidInput("the points must not lie on a line".into()))
}

/// Point pairs of `D` dimensions, and the general affine model between them.
struct General<const D: usize> {
    from: Vec<SVector<f64, D>>,
    to: Vec<SVector<f64, D>>,
}

/// Sums over chosen pairs.
struct Moments<const D: usize> {
    from: SVector<f64, D>,
    to: SVector<f64, D>,
    /// `sum (from - mean) (from - mean)^T`
    spread: SMatrix<f64, D, D>,
    /// `sum (to - mean) (from - mean)^T`
    cross: SMatrix<f64, D, D>,
}

impl<const D: usize> General<D> {
    fn new(from: &[nalgebra::Point<f64, D>], to: &[nalgebra::Point<f64, D>]) -> Result<Self> {
        if from.len() != to.len() {
            return Err(Error::InvalidInput(format!(
                "{} source and {} target points",
                from.len(),
                to.len()
            )));
        }
        let finite = |p: &nalgebra::Point<f64, D>| p.coords.iter().all(|v| v.is_finite());
        if !from.iter().chain(to).all(finite) {
            return Err(Error::InvalidInput("the points must be finite".into()));
        }
        Ok(Self {
            from: from.iter().map(|p| p.coords).collect(),
            to: to.iter().map(|p| p.coords).collect(),
        })
    }

    fn moments(&self, chosen: &[usize]) -> Moments<D> {
        let per = 1.0 / chosen.len() as f64;
        let mut m = Moments {
            from: SVector::zeros(),
            to: SVector::zeros(),
            spread: SMatrix::zeros(),
            cross: SMatrix::zeros(),
        };
        for &i in chosen {
            m.from += self.from[i] * per;
            m.to += self.to[i] * per;
        }
        for &i in chosen {
            let (a, b) = (self.from[i] - m.from, self.to[i] - m.to);
            m.spread += a * a.transpose();
            m.cross += b * a.transpose();
        }
        m
    }

    /// The least-squares linear part and translation.
    fn fit(&self, chosen: &[usize]) -> Option<(SMatrix<f64, D, D>, SVector<f64, D>)> {
        if chosen.len() <= D {
            return None;
        }
        let m = self.moments(chosen);
        let inverse = m.spread.try_inverse()?;
        // Points in a plane, or on a line in 2-D: the inverse is rounding.
        if !(m.spread.norm() * inverse.norm() < 1e12) {
            return None;
        }
        let linear = m.cross * inverse;
        Some((linear, m.to - linear * m.from))
    }

    fn errors(
        &self,
        linear: &SMatrix<f64, D, D>,
        shift: &SVector<f64, D>,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        for (i, e) in points.zip(out) {
            *e = (linear * self.from[i] + shift - self.to[i]).norm_squared();
        }
    }

    fn first_two(&self) -> Vec<Point2<f64>> {
        self.from.iter().map(|p| Point2::new(p[0], p[1])).collect()
    }
}

/// The common part of the two general affine models, whose matrix types
/// differ.
macro_rules! general_problem {
    ($dimensions:literal, $model:ty) => {
        impl Problem for General<$dimensions> {
            type Model = $model;
            const SAMPLE: usize = $dimensions + 1;

            fn len(&self) -> usize {
                self.from.len()
            }

            fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>) {
                models.extend(self.refit(sample, &<$model>::zeros()));
            }

            fn refit(&self, inliers: &[usize], _: &Self::Model) -> Option<Self::Model> {
                let (linear, shift) = self.fit(inliers)?;
                let mut model = <$model>::zeros();
                model.fixed_columns_mut::<$dimensions>(0).copy_from(&linear);
                model.set_column($dimensions, &shift);
                Some(model)
            }

            fn squared_errors(
                &self,
                model: &Self::Model,
                points: impl Iterator<Item = usize>,
                out: &mut [f64],
            ) {
                let linear = model.fixed_columns::<$dimensions>(0).into_owned();
                let shift = model.column($dimensions).into_owned();
                self.errors(&linear, &shift, points, out);
            }

            fn positions(&self) -> Vec<Point2<f64>> {
                self.first_two()
            }
        }
    };
}
general_problem!(2, Matrix2x3<f64>);
general_problem!(3, Matrix3x4<f64>);

/// Rotation, uniform scale and translation in the plane.
struct Partial(General<2>);

impl Problem for Partial {
    type Model = Matrix2x3<f64>;
    const SAMPLE: usize = 2;

    fn len(&self) -> usize {
        self.0.from.len()
    }

    fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>) {
        models.extend(self.refit(sample, &Matrix2x3::zeros()));
    }

    fn refit(&self, inliers: &[usize], _: &Self::Model) -> Option<Self::Model> {
        let m = self.0.moments(inliers);
        let size = m.spread.trace();
        // Coinciding points.
        if !(size > 1e-24 * m.from.norm_squared().max(1e-200)) {
            return None;
        }
        let a = (m.cross[(0, 0)] + m.cross[(1, 1)]) / size;
        let b = (m.cross[(1, 0)] - m.cross[(0, 1)]) / size;
        let shift: Vector2<f64> = m.to - Matrix2::new(a, -b, b, a) * m.from;
        Some(Matrix2x3::new(a, -b, shift.x, b, a, shift.y))
    }

    fn squared_errors(
        &self,
        model: &Self::Model,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        self.0.squared_errors(model, points, out);
    }

    fn positions(&self) -> Vec<Point2<f64>> {
        self.0.first_two()
    }
}

/// Rotation, translation and optional uniform scale in space.
struct Similar {
    points: General<3>,
    with_scale: bool,
}

impl Similar {
    fn fit(&self, chosen: &[usize]) -> Option<Similarity3<f64>> {
        if chosen.len() < 3 {
            return None;
        }
        let m = self.points.moments(chosen);
        // The SVD does not return on sums that overflowed.
        if !m.cross.iter().all(|v| v.is_finite()) {
            return None;
        }
        let svd = m.cross.svd(true, true);
        let (u, v_t, s) = (svd.u?, svd.v_t?, svd.singular_values);
        let order = s.imax();
        let middle = s.sum() - s.max() - s.min();
        // Points on a line leave the rotation about it open.
        if !(middle > 1e-9 * s[order]) {
            return None;
        }
        // Flip the least certain axis rather than return a reflection.
        let mut signs = Vector3::repeat(1.0);
        if (u * v_t).determinant() < 0.0 {
            signs[s.imin()] = -1.0;
        }
        let rotation: Matrix3<f64> = u * Matrix3::from_diagonal(&signs) * v_t;
        let scale = if self.with_scale {
            s.dot(&signs) / m.spread.trace()
        } else {
            1.0
        };
        if !(scale > 0.0 && scale.is_finite()) {
            return None;
        }
        let rotation =
            UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(rotation));
        let shift = m.to - rotation * m.from * scale;
        Some(Similarity3::from_parts(shift.into(), rotation, scale))
    }
}

impl Problem for Similar {
    type Model = Similarity3<f64>;
    const SAMPLE: usize = 3;

    fn len(&self) -> usize {
        self.points.from.len()
    }

    fn solve(&self, sample: &[usize], models: &mut Vec<Self::Model>) {
        models.extend(self.fit(sample));
    }

    fn refit(&self, inliers: &[usize], _: &Self::Model) -> Option<Self::Model> {
        self.fit(inliers)
    }

    fn squared_errors(
        &self,
        model: &Self::Model,
        points: impl Iterator<Item = usize>,
        out: &mut [f64],
    ) {
        let linear = model.isometry.rotation.to_rotation_matrix().into_inner() * model.scaling();
        let shift = model.isometry.translation.vector;
        self.points.errors(&linear, &shift, points, out);
    }

    fn positions(&self) -> Vec<Point2<f64>> {
        self.points.first_two()
    }
}
