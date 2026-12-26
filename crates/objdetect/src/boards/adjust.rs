//! Least squares over the poses of frames and markers.
//!
//! A marker is rigid: its four corners move together, with six parameters
//! instead of the twelve of four free points, and its size gives the scale.
//! The normal equations therefore have one 6x6 block per frame and per marker,
//! and one for each marker in each frame.

use super::MountedCamera;
use cv_core::{LensModel, Pose};
use cv_optimize::block_cholesky::{BlockCholesky, BlockSymmetric};
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{Matrix2x3, Matrix3, Matrix6, Point2, Rotation3, Vector2, Vector3, Vector6};
use rayon::prelude::*;

/// Depth at or below which a point has no pixel.
const MIN_DEPTH: f64 = 1e-9;
/// Squared error of a marker with a corner that has no pixel. It is finite, so
/// that one such marker does not make all poses look equally bad.
pub(super) const BEHIND: f64 = 1e12;
/// Sightings from which on they are handled in parallel.
const PARALLEL: usize = 64;

/// A rotation and a translation in the form the inner loops use.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rigid {
    pub r: Matrix3<f64>,
    pub t: Vector3<f64>,
}

impl Rigid {
    pub fn identity() -> Self {
        Self {
            r: Matrix3::identity(),
            t: Vector3::zeros(),
        }
    }

    pub fn apply(&self, p: &Vector3<f64>) -> Vector3<f64> {
        self.r * p + self.t
    }

    /// First `other`, then `self`.
    pub fn after(&self, other: &Self) -> Self {
        Self {
            r: self.r * other.r,
            t: self.r * other.t + self.t,
        }
    }

    pub fn inverse(&self) -> Self {
        let r = self.r.transpose();
        Self {
            r,
            t: -(r * self.t),
        }
    }

    /// The angle of the rotation from `other` to `self`.
    pub fn angle_to(&self, other: &Self) -> f64 {
        // From the chord, which is exact for small angles too.
        let chord = (self.r - other.r).norm() / 8f64.sqrt();
        2.0 * chord.min(1.0).asin()
    }

    /// Turned by the first half of `step` and shifted by the second.
    fn moved(&self, step: &Vector6<f64>) -> Self {
        let turn = Rotation3::new(step.fixed_rows::<3>(0).into_owned());
        Self {
            r: turn.matrix() * self.r,
            t: self.t + step.fixed_rows::<3>(3),
        }
    }
}

impl From<&Pose> for Rigid {
    fn from(pose: &Pose) -> Self {
        Self {
            r: pose.rotation_matrix(),
            t: pose.translation,
        }
    }
}

impl From<Rigid> for Pose {
    fn from(rigid: Rigid) -> Self {
        Pose::new(rigid.r, rigid.t)
    }
}

/// A camera with its place in the rig worked out.
pub(super) struct Eye<L> {
    pub camera: MountedCamera<L>,
    pub cam_from_rig: Rigid,
}

impl<L: LensModel> Eye<L> {
    pub fn new(camera: &MountedCamera<L>) -> Self {
        Self {
            camera: *camera,
            cam_from_rig: Rigid::from(&camera.cam_from_rig),
        }
    }

    /// The pixel of a point in the frame of the rig.
    fn pixel(&self, p: &Vector3<f64>) -> Option<Vector2<f64>> {
        let c = self.cam_from_rig.apply(p);
        if c.z.is_nan() || c.z <= MIN_DEPTH {
            return None;
        }
        let k = &self.camera.intrinsics;
        let (x, y) = self.camera.lens.distort(c.x / c.z, c.y / c.z);
        Some(Vector2::new(k.fx * x + k.cx, k.fy * y + k.cy))
    }

    /// The derivative of [`Self::pixel`] by the point.
    fn pixel_jacobian(&self, p: &Vector3<f64>) -> Matrix2x3<f64> {
        let c = self.cam_from_rig.apply(p);
        let k = &self.camera.intrinsics;
        let (x, y, iz) = (c.x / c.z, c.y / c.z, 1.0 / c.z);
        let [[xx, xy], [yx, yy]] = self.camera.lens.point_jacobian(x, y);
        Matrix2x3::new(
            k.fx * xx * iz,
            k.fx * xy * iz,
            -k.fx * (xx * x + xy * y) * iz,
            k.fy * yx * iz,
            k.fy * yy * iz,
            -k.fy * (yx * x + yy * y) * iz,
        ) * self.cam_from_rig.r
    }
}

/// A marker in an image. `frame` and `marker` say which poses of an
/// [`Adjustment`] apply.
#[derive(Debug, Clone, Copy)]
pub(super) struct Sighting {
    pub frame: usize,
    pub camera: usize,
    pub marker: usize,
    /// The corners in the frame of the marker (or of the board, for a marker
    /// that never moves).
    pub object: [Vector3<f64>; 4],
    pub pixels: [Point2<f64>; 4],
}

impl Sighting {
    /// Sum of the squared pixel distances of the four corners.
    pub fn squared_error<L: LensModel>(
        &self,
        eyes: &[Eye<L>],
        rig_from_map: &Rigid,
        map_from_marker: &Rigid,
    ) -> f64 {
        let mut sum = 0.0;
        for (o, seen) in self.object.iter().zip(&self.pixels) {
            let p = rig_from_map.apply(&map_from_marker.apply(o));
            match eyes[self.camera].pixel(&p) {
                Some(pixel) => sum += (pixel - seen.coords).norm_squared(),
                None => return BEHIND,
            }
        }
        // A NaN would pass every comparison below it.
        if sum <= BEHIND { sum } else { BEHIND }
    }
}

/// The part of one sighting in the normal equations.
struct Share {
    frame: Matrix6<f64>,
    marker: Matrix6<f64>,
    /// Row: marker, column: frame.
    both: Matrix6<f64>,
    frame_gradient: Vector6<f64>,
    marker_gradient: Vector6<f64>,
}

/// Frames that see markers. Every frame can move, and the markers that are
/// `free`.
pub(super) struct Adjustment<'a, L> {
    pub eyes: &'a [Eye<L>],
    pub sightings: Vec<Sighting>,
    /// Rig from map.
    pub frames: Vec<Rigid>,
    /// Map from marker.
    pub markers: Vec<Rigid>,
    pub free: Vec<bool>,
    /// Applied to the summed squared error of the four corners of a marker.
    pub kernel: RobustKernel,
}

impl<L: LensModel> Adjustment<'_, L> {
    /// The sum of the kernel over all sightings.
    pub fn cost(&self) -> f64 {
        self.cost_of(&self.frames, &self.markers)
    }

    fn cost_of(&self, frames: &[Rigid], markers: &[Rigid]) -> f64 {
        let one = |s: &Sighting| {
            let error = s.squared_error(self.eyes, &frames[s.frame], &markers[s.marker]);
            self.kernel.evaluate(error).0
        };
        in_order(&self.sightings, one).into_iter().sum()
    }

    /// Lowers the cost with at most `steps` steps of Levenberg-Marquardt, and
    /// returns it.
    pub fn solve(&mut self, steps: usize) -> f64 {
        // With a kernel the steps shrink slowly, and the result is a start or a
        // cost to compare: least squares without one gives the final poses.
        let enough = match self.kernel {
            RobustKernel::None => 1e-13,
            _ => 1e-5,
        };
        let mut cost = self.cost();
        let mut slot = vec![None; self.markers.len()];
        let mut nodes = self.frames.len();
        for (slot, _) in slot.iter_mut().zip(&self.free).filter(|(_, free)| **free) {
            *slot = Some(nodes);
            nodes += 1;
        }
        let pairs = (self.sightings.iter()).filter_map(|s| Some((slot[s.marker]?, s.frame)));
        let Some(mut matrix) = BlockSymmetric::<6>::from_pattern(nodes, pairs) else {
            return cost;
        };
        let mut cholesky = BlockCholesky::analyze(&matrix);
        let negligible = 1e-20 * self.sightings.len() as f64;

        let mut lambda = 1e-4;
        let mut shares = self.shares();
        for _ in 0..steps {
            if cost <= negligible {
                break;
            }
            let trial = self
                .step(&shares, &slot, lambda, &mut matrix, &mut cholesky)
                .map(|step| self.moved(&step, &slot))
                .map(|(frames, markers)| (self.cost_of(&frames, &markers), frames, markers));
            match trial {
                Some((lower, frames, markers)) if lower < cost => {
                    let done = cost - lower <= enough * cost;
                    (cost, self.frames, self.markers) = (lower, frames, markers);
                    if done {
                        break;
                    }
                    lambda = f64::max(lambda * 0.1, 1e-12);
                    shares = self.shares();
                }
                _ => {
                    lambda *= 10.0;
                    if lambda > 1e8 {
                        break;
                    }
                }
            }
        }
        cost
    }

    fn step(
        &self,
        shares: &[Option<Share>],
        slot: &[Option<usize>],
        lambda: f64,
        matrix: &mut BlockSymmetric<6>,
        cholesky: &mut BlockCholesky<6>,
    ) -> Option<Vec<Vector6<f64>>> {
        let mut diagonal = vec![Vector6::zeros(); matrix.len()];
        let mut right = vec![Vector6::zeros(); matrix.len()];
        matrix.set_zero();
        for (s, share) in self.sightings.iter().zip(shares) {
            let Some(share) = share else { continue };
            matrix.add(s.frame, s.frame, &share.frame);
            diagonal[s.frame] += share.frame.diagonal();
            right[s.frame] -= share.frame_gradient;
            if let Some(node) = slot[s.marker] {
                matrix.add(node, node, &share.marker);
                matrix.add(node, s.frame, &share.both);
                diagonal[node] += share.marker.diagonal();
                right[node] -= share.marker_gradient;
            }
        }
        for (node, diagonal) in diagonal.iter().enumerate() {
            // A pose that nothing measures stays where it is. A constant for all
            // would hold back maps in small units, whose numbers are large.
            let damping = diagonal.map(|d| if d > 0.0 { lambda * d } else { 1.0 });
            matrix.add(node, node, &Matrix6::from_diagonal(&damping));
        }
        if !cholesky.factor(matrix) {
            return None;
        }
        cholesky.solve_in_place(&mut right);
        (right.iter().all(|step| step.iter().all(|v| v.is_finite()))).then_some(right)
    }

    fn moved(&self, step: &[Vector6<f64>], slot: &[Option<usize>]) -> (Vec<Rigid>, Vec<Rigid>) {
        let frames = self.frames.iter().zip(step).map(|(f, s)| f.moved(s));
        let markers = (self.markers.iter().zip(slot))
            .map(|(m, slot)| slot.map_or(*m, |node| m.moved(&step[node])));
        (frames.collect(), markers.collect())
    }

    fn shares(&self) -> Vec<Option<Share>> {
        in_order(&self.sightings, |s| self.share(s))
    }

    fn share(&self, s: &Sighting) -> Option<Share> {
        let (frame, marker) = (&self.frames[s.frame], &self.markers[s.marker]);
        let eye = &self.eyes[s.camera];
        let mut out = Share {
            frame: Matrix6::zeros(),
            marker: Matrix6::zeros(),
            both: Matrix6::zeros(),
            frame_gradient: Vector6::zeros(),
            marker_gradient: Vector6::zeros(),
        };
        let mut squared = 0.0;
        for (o, seen) in s.object.iter().zip(&s.pixels) {
            let around_marker = marker.r * o;
            let around_frame = frame.r * (around_marker + marker.t);
            let p = around_frame + frame.t;
            let error = eye.pixel(&p)? - seen.coords;
            squared += error.norm_squared();
            let by_point = eye.pixel_jacobian(&p);
            for (row, error) in by_point.row_iter().zip(error.iter()) {
                // d (w x a) . g = w . (a x g)
                let g = row.transpose();
                let f = join(around_frame.cross(&g), g);
                let g = frame.r.tr_mul(&g);
                let m = join(around_marker.cross(&g), g);
                out.frame += f * f.transpose();
                out.marker += m * m.transpose();
                out.both += m * f.transpose();
                out.frame_gradient += f * *error;
                out.marker_gradient += m * *error;
            }
        }
        let weight = self.kernel.evaluate(squared).1;
        if !(squared < BEHIND && weight.is_finite()) {
            return None;
        }
        out.frame *= weight;
        out.marker *= weight;
        out.both *= weight;
        out.frame_gradient *= weight;
        out.marker_gradient *= weight;
        Some(out)
    }
}

fn join(a: Vector3<f64>, b: Vector3<f64>) -> Vector6<f64> {
    Vector6::new(a.x, a.y, a.z, b.x, b.y, b.z)
}

/// `f` of every item, in their order, in parallel if there are many.
fn in_order<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Send + Sync) -> Vec<R> {
    if items.len() < PARALLEL {
        items.iter().map(f).collect()
    } else {
        items.par_iter().with_min_len(16).map(f).collect()
    }
}
