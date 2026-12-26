//! The pose of a rig from markers in known places.

use super::BoardPose;
use super::adjust::{Adjustment, Eye, Rigid, Sighting};
use cv_calib3d::{PlanarPose, solve_pnp_ippe};
use cv_core::LensModel;
use cv_optimize::robust_kernel::RobustKernel;
use nalgebra::{Matrix3, Point2, Point3, Vector3};

/// The largest markers of a view each propose two poses.
const MAX_PROPOSERS: usize = 32;
/// Different poses that are refined before one is chosen.
const MAX_STARTS: usize = 4;
/// Proposals that differ by less than this angle are refined once.
pub(super) const SAME_START: f64 = 0.1;
/// Refined poses that differ by less than this angle are the same minimum.
pub(super) const SAME_MINIMUM: f64 = 0.02;
const STEPS: usize = 30;

/// A marker in the image of a camera, and its corners on the board.
#[derive(Debug, Clone, Copy)]
pub(super) struct Seen {
    pub camera: usize,
    pub id: usize,
    pub object: [Vector3<f64>; 4],
    pub pixels: [Point2<f64>; 4],
}

impl Seen {
    fn sighting(&self) -> Sighting {
        Sighting {
            frame: 0,
            camera: self.camera,
            marker: 0,
            object: self.object,
            pixels: self.pixels,
        }
    }

    /// The area in the image.
    pub fn area(&self) -> f64 {
        let p = &self.pixels;
        ((p[2] - p[0]).perp(&(p[3] - p[1])) / 2.0).abs()
    }

    /// The poses of the board in the frame of the rig that this marker alone
    /// allows, not refined.
    fn proposals<L: LensModel>(&self, eyes: &[Eye<L>]) -> Vec<Rigid> {
        let eye = &eyes[self.camera];
        let object = self.object.map(Point3::from);
        let camera = &eye.camera;
        let rig_from_cam = eye.cam_from_rig.inverse();
        solve_pnp_ippe(&object, &self.pixels, &camera.intrinsics, &camera.lens)
            .map(|poses| {
                poses
                    .map(|p| rig_from_cam.after(&Rigid::from(&p.pose)))
                    .to_vec()
            })
            .unwrap_or_default()
    }
}

/// The pose of a rig, from the frame of the board.
pub(super) struct Fit {
    pub pose: Rigid,
    /// The other minimum.
    pub other: Option<Rigid>,
    /// Sum of the squared pixel distances of the used corners, for both.
    pub squared: f64,
    pub other_squared: f64,
    /// Which of the markers were used.
    pub used: Vec<bool>,
}

impl Fit {
    pub fn report(&self, seen: &[Seen]) -> BoardPose {
        let used: Vec<(usize, usize)> = (seen.iter().zip(&self.used))
            .filter(|(_, used)| **used)
            .map(|(s, _)| (s.camera, s.id))
            .collect();
        let rms = |squared: f64| (squared / (4 * used.len()) as f64).sqrt();
        BoardPose {
            pose: self.pose.into(),
            rms_error: rms(self.squared),
            other: self.other.map(|pose| PlanarPose {
                pose: pose.into(),
                rms_error: rms(self.other_squared),
            }),
            used,
        }
    }
}

/// The kernel that discounts a marker from a root mean square error of
/// `max_error` pixels on.
pub(super) fn cauchy(max_error: f64) -> RobustKernel {
    RobustKernel::Cauchy(2.0 * max_error)
}

/// The pose that agrees best with the markers. `None` if no marker is within
/// `max_error`.
pub(super) fn fit_pose<L: LensModel>(
    eyes: &[Eye<L>],
    seen: &[Seen],
    max_error: f64,
) -> Option<Fit> {
    let sightings: Vec<Sighting> = seen.iter().map(Seen::sighting).collect();
    let still = Rigid::identity();
    let kernel = cauchy(max_error);
    let cost = |pose: &Rigid| -> f64 {
        (sightings.iter())
            .map(|s| kernel.evaluate(s.squared_error(eyes, pose, &still)).0)
            .sum()
    };
    let refine = |start: &Rigid, sightings: Vec<Sighting>, kernel: RobustKernel| {
        let mut problem = Adjustment {
            eyes,
            sightings,
            frames: vec![*start],
            markers: vec![still],
            free: vec![false],
            kernel,
        };
        let cost = problem.solve(STEPS);
        (problem.frames[0], cost)
    };

    // 1. The best of what the markers propose, alone and all together.
    let mut proposers: Vec<&Seen> = seen.iter().collect();
    proposers.sort_by(|a, b| b.area().total_cmp(&a.area()));
    proposers.truncate(MAX_PROPOSERS);
    let mut proposals: Vec<(f64, Rigid)> = (proposers.iter())
        .flat_map(|s| s.proposals(eyes))
        .chain(proposals_of_plane(eyes, seen))
        .map(|pose| (cost(&pose), pose))
        .collect();
    proposals.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut starts: Vec<Rigid> = Vec::new();
    for (_, pose) in proposals {
        if starts.len() < MAX_STARTS && starts.iter().all(|s| s.angle_to(&pose) > SAME_START) {
            starts.push(pose);
        }
    }
    let (mut pose, _) = (starts.iter())
        .map(|start| refine(start, sightings.clone(), kernel))
        .min_by(|a, b| a.1.total_cmp(&b.1))?;

    // 2. Least squares on the markers that agree, until they stay the same.
    let within = |pose: &Rigid| -> Vec<bool> {
        let limit = 4.0 * max_error * max_error;
        (sightings.iter())
            .map(|s| s.squared_error(eyes, pose, &still) <= limit)
            .collect()
    };
    let only = |used: &[bool]| -> Vec<Sighting> {
        let both = sightings.iter().zip(used);
        both.filter(|(_, used)| **used).map(|(s, _)| *s).collect()
    };
    let mut used = within(&pose);
    for _ in 0..5 {
        (pose, _) = refine(&pose, only(&used), RobustKernel::None);
        let now = within(&pose);
        if now == used {
            break;
        }
        used = now;
    }
    let chosen = only(&used);
    if chosen.is_empty() {
        return None;
    }
    let squared = (chosen.iter())
        .map(|s| s.squared_error(eyes, &pose, &still))
        .sum();

    // 3. The target tilted the other way.
    let mut fit = Fit {
        pose,
        other: None,
        squared,
        other_squared: f64::INFINITY,
        used,
    };
    if let Some(start) = tilted_the_other_way(eyes, &pose, &chosen) {
        let (other, other_squared) = refine(&start, chosen, RobustKernel::None);
        if other.angle_to(&pose) > SAME_MINIMUM && other_squared < super::adjust::BEHIND {
            (fit.other, fit.other_squared) = (Some(other), other_squared);
        }
        if other_squared < fit.squared {
            fit.pose = other;
            fit.squared = other_squared;
            (fit.other, fit.other_squared) = (fit.other.map(|_| pose), squared);
        }
    }
    Some(fit)
}

/// The two poses from all markers of one image, if they are in one plane.
fn proposals_of_plane<L: LensModel>(eyes: &[Eye<L>], seen: &[Seen]) -> Vec<Rigid> {
    let [first, rest @ ..] = seen else {
        return Vec::new();
    };
    if rest.is_empty() || rest.iter().any(|s| s.camera != first.camera) {
        return Vec::new();
    }
    let object: Vec<Point3<f64>> = (seen.iter())
        .flat_map(|s| s.object.map(Point3::from))
        .collect();
    let pixels: Vec<Point2<f64>> = seen.iter().flat_map(|s| s.pixels).collect();
    let eye = &eyes[first.camera];
    let rig_from_cam = eye.cam_from_rig.inverse();
    solve_pnp_ippe(&object, &pixels, &eye.camera.intrinsics, &eye.camera.lens)
        .map(|poses| {
            poses
                .map(|p| rig_from_cam.after(&Rigid::from(&p.pose)))
                .to_vec()
        })
        .unwrap_or_default()
}

/// The pose mirrored at the plane through the middle of the markers that faces
/// the camera, and at the plane of the markers. Without perspective a flat
/// target looks the same in both. `None` for markers in different planes.
fn tilted_the_other_way<L: LensModel>(
    eyes: &[Eye<L>],
    pose: &Rigid,
    sightings: &[Sighting],
) -> Option<Rigid> {
    let points: Vec<Vector3<f64>> = sightings.iter().flat_map(|s| s.object).collect();
    let middle = points.iter().sum::<Vector3<f64>>() / points.len() as f64;
    let mut scatter = Matrix3::zeros();
    for p in &points {
        scatter += (p - middle) * (p - middle).transpose();
    }
    let eigen = scatter.symmetric_eigen();
    let thin = eigen.eigenvalues.imin();
    // A hundredth of the extent: markers on one wall, measured by a map.
    if eigen.eigenvalues[thin] > 1e-4 * eigen.eigenvalues.max() {
        return None;
    }
    let normal = eigen.eigenvectors.column(thin).into_owned();
    // The centre of the camera, or the mean of those of the cameras.
    let eye: Vector3<f64> = (sightings.iter())
        .map(|s| eyes[s.camera].cam_from_rig.inverse().t)
        .sum::<Vector3<f64>>()
        / sightings.len() as f64;
    let there = pose.apply(&middle);
    let sight = (there - eye).try_normalize(0.0)?;
    let mirror = |v: Vector3<f64>| Matrix3::identity() - 2.0 * v * v.transpose();
    let r = mirror(sight) * pose.r * mirror(normal);
    Some(Rigid {
        r,
        t: there - r * middle,
    })
}
