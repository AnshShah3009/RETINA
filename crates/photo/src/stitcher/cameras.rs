//! The first guess of all cameras from the motions between pairs of images,
//! and the horizon of the finished ones.

use nalgebra::{Matrix3, Point2, Vector3};

use super::StitchMotion;
use super::matching::Link;

/// A camera that turns about its centre, or a flat scan.
#[derive(Debug, Clone)]
pub(super) struct Camera {
    pub focal: f64,
    pub center: Point2<f64>,
    /// For a rotation, turns directions in the camera into directions in the
    /// panorama. For a similarity, maps pixels onto the panorama.
    pub matrix: Matrix3<f64>,
}

impl Camera {
    /// The pinhole matrix.
    pub fn intrinsics(&self) -> Matrix3<f64> {
        let (f, c) = (self.focal, self.center);
        Matrix3::new(f, 0.0, c.x, 0.0, f, c.y, 0.0, 0.0, 1.0)
    }

    fn inverse_intrinsics(&self) -> Matrix3<f64> {
        let (f, c) = (self.focal, self.center);
        let inverse = [1.0 / f, 0.0, -c.x / f, 0.0, 1.0 / f, -c.y / f];
        Matrix3::from_row_slice(&[&inverse[..], &[0.0, 0.0, 1.0]].concat())
    }

    /// Maps homogeneous pixels to directions in the panorama, or to places on it.
    pub fn to_world(&self, motion: StitchMotion) -> Matrix3<f64> {
        match motion {
            StitchMotion::Rotation => self.matrix * self.inverse_intrinsics(),
            StitchMotion::Similarity => self.matrix,
        }
    }

    /// How [`Camera::to_world`] changes with each step of [`Camera::moved`].
    pub fn derivatives(&self, motion: StitchMotion) -> [Matrix3<f64>; 4] {
        match motion {
            StitchMotion::Rotation => {
                let inverse = self.inverse_intrinsics();
                let mut by_focal = -inverse;
                by_focal[(2, 2)] = 0.0;
                let turn = |axis: Vector3<f64>| self.matrix * axis.cross_matrix() * inverse;
                [
                    self.matrix * by_focal,
                    turn(Vector3::x()),
                    turn(Vector3::y()),
                    turn(Vector3::z()),
                ]
            }
            StitchMotion::Similarity => {
                let unit = |cells: &[(usize, usize, f64)]| {
                    let mut m = Matrix3::zeros();
                    for &(r, c, v) in cells {
                        m[(r, c)] = v;
                    }
                    m
                };
                [
                    unit(&[(0, 0, 1.0), (1, 1, 1.0)]),
                    unit(&[(0, 1, -1.0), (1, 0, 1.0)]),
                    unit(&[(0, 2, 1.0)]),
                    unit(&[(1, 2, 1.0)]),
                ]
            }
        }
    }

    /// The camera after a step: the logarithm of the focal length and a turn,
    /// or the four numbers of the similarity.
    pub fn moved(&self, motion: StitchMotion, step: [f64; 4]) -> Self {
        let [a, b, c, d] = step;
        let mut moved = self.clone();
        match motion {
            StitchMotion::Rotation => {
                moved.focal *= a.clamp(-1.0, 1.0).exp();
                let turn = nalgebra::Rotation3::new(Vector3::new(b, c, d));
                moved.matrix = nearest_rotation(&(self.matrix * turn.matrix()));
            }
            StitchMotion::Similarity => {
                moved.matrix += Matrix3::new(a, -b, c, b, a, d, 0.0, 0.0, 0.0);
            }
        }
        moved
    }
}

/// The rotation closest to a matrix with a positive determinant.
fn nearest_rotation(m: &Matrix3<f64>) -> Matrix3<f64> {
    let svd = m.svd(true, true);
    match (svd.u, svd.v_t) {
        (Some(u), Some(v_t)) if (u * v_t).determinant() > 0.0 => u * v_t,
        _ => Matrix3::identity(),
    }
}

/// The turn that a homography from one camera to another comes closest to.
fn turn_between(link: &Link, from: &Camera, to: &Camera) -> Matrix3<f64> {
    let m = to.inverse_intrinsics() * link.transform * from.intrinsics();
    nearest_rotation(&(m / m.determinant().abs().cbrt().max(1e-300)))
}

/// The focal length with which turns explain the matches of all links best.
///
/// A search over all lengths a lens can have. Formulas for the focal length of
/// one homography, as in `cv::detail::focalsFromHomography`, have no solution
/// for many of them and amplify the noise of the others. Lengths are in units
/// of `size`, the usual side of an image, from extremely wide to a telescope.
pub(super) fn guess_focal(links: &[Link], cameras: &[Camera], size: f64) -> f64 {
    let candidates = (-14..=30).map(|step| size * (0.1 * f64::from(step)).exp());
    let cost = |focal: f64| -> f64 {
        let error = |link: &Link| -> f64 {
            let camera = |i: usize| Camera {
                focal,
                ..cameras[i].clone()
            };
            let (from, to) = (camera(link.from), camera(link.to));
            let map = to.intrinsics() * turn_between(link, &from, &to) * from.inverse_intrinsics();
            let step = link.points.len().div_ceil(60);
            let some = link.points.iter().step_by(step);
            let count = some.clone().count().max(1) as f64;
            some.map(|(p, q)| {
                let x = map * p.to_homogeneous();
                let miss = Point2::from_homogeneous(x).map_or(f64::INFINITY, |x| (x - q).norm());
                miss.min(10.0 * super::matching::THRESHOLD)
            })
            .sum::<f64>()
                / count
        };
        // Images that do not tell the length get a usual one.
        let unusual = 1e-3 * (focal / size).ln().powi(2);
        unusual + links.iter().map(error).sum::<f64>() / links.len().max(1) as f64
    };
    candidates
        .map(|focal| (cost(focal), focal))
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(size, |(_, focal)| focal)
}

/// Places the `images` relative to each other along the links with the most
/// matches. Returns the image in the middle of them, which stays where it is.
pub(super) fn chain(
    images: &[usize],
    links: &[Link],
    motion: StitchMotion,
    cameras: &mut [Camera],
) -> usize {
    // The maximum spanning tree by Prim's algorithm; ties keep the first link.
    let mut tree: Vec<&Link> = Vec::new();
    let mut reached = vec![images[0]];
    while reached.len() < images.len() {
        let has = |i: usize| reached.contains(&i);
        let next = links
            .iter()
            .filter(|l| has(l.from) != has(l.to))
            .reduce(|best, l| {
                if l.points.len() > best.points.len() {
                    l
                } else {
                    best
                }
            });
        let Some(next) = next else { break };
        reached.push(if has(next.from) { next.to } else { next.from });
        tree.push(next);
    }

    // The parent of every image but the first, in the order they are reached.
    let walk = |root: usize| {
        let mut order: Vec<(usize, usize, &Link)> = Vec::new();
        let mut depth = vec![(root, 0)];
        let mut next = 0;
        while next < depth.len() {
            let (at, steps) = depth[next];
            next += 1;
            for link in &tree {
                let other = if link.from == at { link.to } else { link.from };
                if (link.from == at || link.to == at) && depth.iter().all(|d| d.0 != other) {
                    depth.push((other, steps + 1));
                    order.push((at, other, link));
                }
            }
        }
        (depth.last().map_or(0, |d| d.1), order)
    };
    let root = images
        .iter()
        .copied()
        .min_by_key(|&i| walk(i).0)
        .unwrap_or(images[0]);
    cameras[root].matrix = Matrix3::identity();
    for (parent, child, link) in walk(root).1 {
        let backward = link.to == child;
        let step = match motion {
            StitchMotion::Rotation => {
                let turn = turn_between(link, &cameras[link.from], &cameras[link.to]);
                if backward { turn.transpose() } else { turn }
            }
            StitchMotion::Similarity if backward => {
                link.transform.try_inverse().unwrap_or(Matrix3::identity())
            }
            StitchMotion::Similarity => link.transform,
        };
        cameras[child].matrix = cameras[parent].matrix * step;
    }
    root
}

/// The turn of the whole panorama that makes the horizon level and puts the
/// middle of the images straight ahead.
///
/// People hold a camera level, so the vertical is the direction that the
/// horizontal axes of all images are square to, whichever way it was tilted
/// (Brown and Lowe, 2007). Images above each other leave this open; then it is
/// the one closest to their vertical axes, where OpenCV takes any.
pub(super) fn leveling(rotations: &[Matrix3<f64>]) -> Matrix3<f64> {
    let sum = |column: usize| -> Vector3<f64> {
        rotations
            .iter()
            .map(|r| r.column(column).into_owned())
            .sum()
    };
    let spread: Matrix3<f64> = rotations
        .iter()
        .map(|r| r.column(0) * r.column(0).transpose())
        .sum();
    let eigen = spread.symmetric_eigen();
    let mut order = [0, 1, 2];
    order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
    let axis = |i: usize| -> Vector3<f64> { eigen.eigenvectors.column(order[i]).into_owned() };
    let mut down = axis(0);
    // Two free directions: the horizontal axes are one and the same to within
    // half a degree.
    if eigen.eigenvalues[order[1]] < 1e-4 * rotations.len() as f64 {
        let vertical = sum(1);
        let square = vertical - axis(2) * axis(2).dot(&vertical);
        down = square.try_normalize(1e-6).unwrap_or(down);
    }
    if down.dot(&sum(1)) < 0.0 {
        down = -down;
    }
    // Images all around have no middle.
    let mut right = down.cross(&sum(2)) / rotations.len() as f64;
    if right.norm() < 0.05 {
        right = rotations
            .iter()
            .map(|r| down.cross(&r.column(2)))
            .fold(right, |a, b| if a.norm() < 0.05 { b } else { a });
    }
    let Some(right) = right.try_normalize(1e-6) else {
        return Matrix3::identity();
    };
    let ahead = right.cross(&down);
    Matrix3::from_rows(&[right.transpose(), down.transpose(), ahead.transpose()])
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use nalgebra::{Rotation3, UnitQuaternion};

    pub fn turn(yaw: f64, pitch: f64, roll: f64) -> Matrix3<f64> {
        // y points down, so a positive pitch looks up.
        (Rotation3::from_axis_angle(&Vector3::y_axis(), yaw)
            * Rotation3::from_axis_angle(&Vector3::x_axis(), pitch)
            * Rotation3::from_axis_angle(&Vector3::z_axis(), roll))
        .into_inner()
    }

    pub fn camera(focal: f64, matrix: Matrix3<f64>) -> Camera {
        Camera {
            focal,
            center: Point2::new(319.5, 239.5),
            matrix,
        }
    }

    /// Exact matches on a grid, as `link` returns them.
    pub fn perfect_links(cameras: &[Camera], motion: StitchMotion) -> Vec<Link> {
        let mut links = Vec::new();
        for from in 0..cameras.len() {
            for to in from + 1..cameras.len() {
                let back = cameras[to].to_world(motion).try_inverse().unwrap();
                let transform = back * cameras[from].to_world(motion);
                let grid = (0..192).map(|i| {
                    Point2::new((i % 16) as f64 * 40.0 + 20.0, (i / 16) as f64 * 40.0 + 20.0)
                });
                let points: Vec<_> = grid
                    .map(|p| (p, transform * p.to_homogeneous()))
                    .filter(|(_, q)| q.z > 0.0)
                    .filter_map(|(p, q)| Some((p, Point2::from_homogeneous(q)?)))
                    .filter(|(_, q)| (0.0..640.0).contains(&q.x) && (0.0..480.0).contains(&q.y))
                    .collect();
                if points.len() >= 8 {
                    links.push(Link {
                        from,
                        to,
                        points,
                        transform: transform / transform[(2, 2)],
                    });
                }
            }
        }
        links
    }

    /// Through a quaternion: `Rotation3::angle` is NaN for a trace that rounds
    /// above 3, as that of two equal rotations often does.
    pub fn angle(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
        let turn = Rotation3::from_matrix_unchecked(a.transpose() * b);
        UnitQuaternion::from_rotation_matrix(&turn).angle()
    }

    #[test]
    fn derivatives_are_the_limits_of_small_steps() {
        let scan = Matrix3::new(1.1, -0.2, 30.0, 0.2, 1.1, -12.0, 0.0, 0.0, 1.0);
        for (motion, camera) in [
            (StitchMotion::Rotation, camera(700.0, turn(0.4, 0.2, -0.1))),
            (StitchMotion::Similarity, camera(1.0, scan)),
        ] {
            for (k, exact) in camera.derivatives(motion).iter().enumerate() {
                let step = |size: f64| {
                    let mut step = [0.0; 4];
                    step[k] = size;
                    camera.moved(motion, step).to_world(motion)
                };
                let slope = (step(1e-5) - step(-1e-5)) / 2e-5;
                assert!(
                    (slope - exact).norm() < 1e-7,
                    "{motion:?} {k}: {slope} {exact}"
                );
            }
        }
    }

    #[test]
    fn exact_matches_give_the_focal_length_and_the_turns() {
        let truth: Vec<Camera> = (0..4)
            .map(|i| camera(800.0, turn(0.25 * f64::from(i), 0.05 * f64::from(i), 0.02)))
            .collect();
        let links = perfect_links(&truth, StitchMotion::Rotation);
        let focal = guess_focal(&links, &truth, 640.0);
        // The nearest of the lengths tried, which are 10 % apart.
        assert!((focal / 800.0).ln().abs() <= 0.05, "{focal}");
        let mut found: Vec<Camera> = truth
            .iter()
            .map(|c| camera(800.0, c.matrix * 0.0))
            .collect();
        let root = chain(&[0, 1, 2, 3], &links, StitchMotion::Rotation, &mut found);
        assert!([1, 2].contains(&root));
        let middle = truth[root].matrix;
        for (found, truth) in found.iter().zip(&truth) {
            let want = middle.transpose() * truth.matrix;
            assert!(angle(&found.matrix, &want) < 1e-6);
        }
    }

    #[test]
    fn leveling_finds_the_horizon_of_tilted_views() {
        // Three views to the right of each other, all looking 20 degrees up,
        // in a frame that is askew.
        let askew = turn(0.7, -0.3, 0.5);
        let level: Vec<_> = [-0.5, 0.0, 0.5].map(|yaw| turn(yaw, 0.35, 0.0)).to_vec();
        let given: Vec<_> = level.iter().map(|r| askew * r).collect();
        let fix = leveling(&given);
        for (given, level) in given.iter().zip(&level) {
            assert!(angle(&(fix * given), level) < 1e-6);
        }
        // Views above each other: the image axes decide.
        let level: Vec<_> = [-0.4, 0.0, 0.4].map(|pitch| turn(0.0, pitch, 0.0)).to_vec();
        let given: Vec<_> = level.iter().map(|r| askew * r).collect();
        let fix = leveling(&given);
        for (given, level) in given.iter().zip(&level) {
            assert!(angle(&(fix * given), level) < 1e-6);
        }
        // All around there is no middle, but there is a horizon.
        let given: Vec<_> = (0..8)
            .map(|i| askew * turn(f64::from(i) * std::f64::consts::FRAC_PI_4, 0.1, 0.0))
            .collect();
        let fix = leveling(&given);
        assert!(given.iter().all(|r| (fix * r.column(0)).y.abs() < 1e-6));
    }
}
