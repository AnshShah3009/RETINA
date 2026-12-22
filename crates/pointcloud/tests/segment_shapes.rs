//! `segment_shapes`: several planes, spheres and cylinders in one cloud.
//!
//! OpenCV 5.1's `SACSegmentation` has no Python binding and no cylinder, so the
//! scenes are checked against the surfaces they were made from, and the final
//! fit against SciPy's `least_squares` on the same points.

mod clouds;

use clouds::SplitMix;
use cv_core::PointCloud;
use cv_pointcloud::{Shape, ShapeKind, ShapeSearch, ShapeSegment, segment_shapes};
use nalgebra::{Point3, Vector3};
use std::f64::consts::TAU;

/// Points at up to 5 mm from their surface, then clutter around them.
struct Scene {
    rng: SplitMix,
    points: Vec<Point3<f32>>,
    normals: Vec<Vector3<f32>>,
}

impl Scene {
    fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix(seed),
            points: Vec::new(),
            normals: Vec::new(),
        }
    }

    fn noise(&mut self) -> f64 {
        0.005 * (2.0 * self.rng.unit() - 1.0)
    }

    fn push(&mut self, p: Vector3<f64>, n: Vector3<f64>) {
        let off = self.noise();
        self.points.push(Point3::from((p + n * off).cast::<f32>()));
        self.normals.push(n.cast());
    }

    /// `count` points of the rectangle spanned by `u` and `v` at `at`.
    fn plane(mut self, count: usize, at: [f64; 3], u: [f64; 3], v: [f64; 3]) -> Self {
        let (at, u, v) = (Vector3::from(at), Vector3::from(u), Vector3::from(v));
        let n = u.cross(&v).normalize();
        for _ in 0..count {
            let p = at + u * self.rng.unit() + v * self.rng.unit();
            self.push(p, n);
        }
        self
    }

    fn sphere(mut self, count: usize, c: [f64; 3], r: f64) -> Self {
        for _ in 0..count {
            let z = 2.0 * self.rng.unit() - 1.0;
            let (s, a) = ((1.0 - z * z).sqrt(), TAU * self.rng.unit());
            let n = Vector3::new(s * a.cos(), s * a.sin(), z);
            self.push(Vector3::from(c) + n * r, n);
        }
        self
    }

    fn cylinder(mut self, count: usize, at: [f64; 3], axis: [f64; 3], r: f64) -> Self {
        let axis = Vector3::from(axis);
        let e1 = axis.cross(&Vector3::new(0.3, -0.5, 0.8)).normalize();
        let e2 = axis.normalize().cross(&e1);
        for _ in 0..count {
            let a = TAU * self.rng.unit();
            let n = e1 * a.cos() + e2 * a.sin();
            let p = Vector3::from(at) + axis * self.rng.unit() + n * r;
            self.push(p, n);
        }
        self
    }

    fn clutter(mut self, count: usize) -> Self {
        for _ in 0..count {
            let mut u = || 6.0 * self.rng.unit() - 3.0;
            let p = Vector3::new(u(), u(), u());
            let n = Vector3::new(u(), u(), u()).normalize();
            self.push(p, n);
        }
        self
    }

    fn cloud(self) -> PointCloud {
        PointCloud::new(self.points)
            .with_normals(self.normals)
            .unwrap()
    }
}

fn find(cloud: &PointCloud, kind: ShapeKind, max_shapes: usize) -> Vec<ShapeSegment> {
    let search = ShapeSearch {
        max_shapes,
        min_inliers: 100,
        ..ShapeSearch::new(kind, 0.01)
    };
    segment_shapes(cloud, &search).unwrap()
}

/// The segment holds the points `from..to` and at most a few of the clutter.
fn assert_members(segment: &ShapeSegment, from: usize, to: usize) {
    let own = segment
        .inliers
        .iter()
        .filter(|i| (from..to).contains(i))
        .count();
    assert_eq!(own, to - from, "points missing from {:?}", segment.shape);
    assert!(
        segment.inliers.len() - own < 30,
        "{} strangers",
        segment.inliers.len() - own
    );
    assert!(segment.inliers.is_sorted());
}

#[test]
fn finds_several_planes() {
    let cloud = Scene::new(1)
        .plane(1000, [-2.0, -2.0, 0.5], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0])
        .plane(700, [2.5, -2.0, 0.6], [0.0, 4.0, 0.0], [0.0, 0.0, 2.0])
        .plane(450, [-2.0, -2.0, -2.0], [1.0, 1.0, 0.0], [0.0, 0.0, 2.0])
        .clutter(800)
        .cloud();
    let found = find(&cloud, ShapeKind::Plane, 10);
    assert_eq!(found.len(), 3, "clutter must not count as a plane");

    let half = 0.5f32.sqrt();
    let want = [
        ([0.0, 0.0, 1.0], -0.5, 0, 1000),
        ([1.0, 0.0, 0.0], -2.5, 1000, 1700),
        ([half, -half, 0.0], 0.0, 1700, 2150),
    ];
    for (segment, (normal, offset, from, to)) in found.iter().zip(want) {
        let Shape::Plane { normal: n, d } = segment.shape else {
            panic!("not a plane")
        };
        let cosine = n.dot(&Vector3::from(normal));
        assert!(cosine.abs() > 0.99999, "{n:?} instead of {normal:?}");
        assert!((d * cosine.signum() - offset).abs() < 2e-3, "d = {d}");
        assert_members(segment, from, to);
    }
}

#[test]
fn finds_several_spheres_and_respects_the_radius_range() {
    let cloud = Scene::new(2)
        .sphere(900, [0.5, 0.0, -1.0], 1.2)
        .sphere(600, [-1.5, 1.0, 1.5], 0.4)
        .clutter(500)
        .cloud();
    let found = find(&cloud, ShapeKind::Sphere, 5);
    assert_eq!(found.len(), 2);
    let want = [([0.5, 0.0, -1.0], 1.2), ([-1.5, 1.0, 1.5], 0.4)];
    for (segment, (at, r)) in found.iter().zip(want) {
        let Shape::Sphere { center, radius } = segment.shape else {
            panic!("not a sphere")
        };
        assert!((center - Point3::from(at)).norm() < 1e-3, "{center:?}");
        assert!((radius - r).abs() < 1e-3, "{radius}");
    }
    assert_members(&found[0], 0, 900);
    assert_members(&found[1], 900, 1500);

    let small = ShapeSearch {
        max_shapes: 5,
        min_inliers: 100,
        radius_range: (0.1, 0.5),
        ..ShapeSearch::new(ShapeKind::Sphere, 0.01)
    };
    let only = segment_shapes(&cloud, &small).unwrap();
    assert_eq!(only.len(), 1);
    assert_members(&only[0], 900, 1500);
}

#[test]
fn finds_several_cylinders() {
    let cloud = Scene::new(3)
        .cylinder(900, [-1.0, 0.5, -2.0], [0.2, 0.1, 3.0], 0.5)
        .cylinder(600, [1.0, -2.0, 0.5], [0.0, 4.0, 0.0], 0.25)
        .clutter(500)
        .cloud();
    let found = find(&cloud, ShapeKind::Cylinder, 5);
    assert_eq!(found.len(), 2);
    let want = [
        ([-1.0, 0.5, -2.0], [0.2, 0.1, 3.0], 0.5),
        ([1.0, -2.0, 0.5], [0.0, 4.0, 0.0], 0.25),
    ];
    for (segment, (at, direction, r)) in found.iter().zip(want) {
        let Shape::Cylinder {
            point,
            axis,
            radius,
        } = segment.shape
        else {
            panic!("not a cylinder")
        };
        let direction = Vector3::from(direction).normalize();
        assert!(axis.dot(&direction).abs() > 0.99999, "{axis:?}");
        let off = direction.cross(&(point - Point3::from(at))).norm();
        assert!(off < 2e-3, "axis is off by {off}");
        assert!((radius - r).abs() < 1e-3, "{radius}");
    }
    assert_members(&found[0], 0, 900);
    assert_members(&found[1], 900, 1500);
}

/// With every point on the surface the result is the least-squares surface.
#[test]
fn final_fit_is_least_squares() {
    let wobble = |i: f64| 0.03 * (i * 1.7).sin();
    let fit = |kind, points: Vec<[f64; 3]>, normals: Vec<[f64; 3]>| {
        let cloud = PointCloud {
            points: points
                .iter()
                .map(|&p| Point3::from(p).cast::<f32>())
                .collect(),
            colors: None,
            normals: Some(normals.iter().map(|&n| Vector3::from(n).cast()).collect()),
        };
        let found = segment_shapes(&cloud, &ShapeSearch::new(kind, 0.2)).unwrap();
        assert_eq!(found[0].inliers.len(), points.len());
        found[0].shape
    };
    let close = |a: f32, b: f64| assert!((a as f64 - b).abs() < 1e-6, "{a} instead of {b}");

    let up = vec![[0.0, 0.0, 1.0]; 24];
    let points = |f: &dyn Fn(f64) -> [f64; 3]| (0..24).map(|i| f(i as f64)).collect::<Vec<_>>();

    let plane = points(&|i| [0.3 * i, i.cos(), 0.1 * i + wobble(i) + 5.0]);
    let Shape::Plane { normal, d } = fit(ShapeKind::Plane, plane, up.clone()) else {
        panic!()
    };
    let s = normal.z.signum();
    close(normal.x * s, -0.31640025983811837);
    close(normal.y * s, -0.0026181497527850706);
    close(normal.z * s, 0.9486221697104932);
    close(d * s, -4.743521553003555);

    let sphere = points(&|i| {
        let (u, v, r) = (i * 0.9, (i * 0.6).cos() * 0.8, 2.0 + wobble(i));
        let s = (1.0 - v * v).sqrt();
        [1.0 + r * s * u.cos(), -2.0 + r * s * u.sin(), 3.0 + r * v]
    });
    let Shape::Sphere { center, radius } = fit(ShapeKind::Sphere, sphere, up) else {
        panic!()
    };
    close(center.x, 1.00072215);
    close(center.y, -1.99943309);
    close(center.z, 3.00083043);
    close(radius, 2.00095042);

    let cylinder = points(&|i| {
        let (u, r) = (i * 0.9, 0.5 + wobble(i));
        [1.0 + r * u.cos(), 2.0 + r * u.sin(), 0.25 * i - 3.0]
    });
    let normals = points(&|i| [(i * 0.9).cos(), (i * 0.9).sin(), 0.0]);
    let Shape::Cylinder {
        point,
        axis,
        radius,
    } = fit(ShapeKind::Cylinder, cylinder, normals)
    else {
        panic!()
    };
    let s = axis.z.signum();
    close(axis.x * s, -0.0031429212716466283);
    close(axis.y * s, 0.0007233048039792514);
    close(axis.z * s, 0.9999947994244973);
    close(point.x, 0.999623851663056);
    close(point.y, 2.0002554067286575);
    close(point.z, -0.12506310412184102);
    close(radius, 0.5011819054458316);
}

/// `f32` keeps steps of 1 mm at these coordinates; the scores are taken
/// relative to the centroid, where nothing more is lost.
#[test]
fn works_far_from_the_origin() {
    let far = Vector3::new(4096.0, -8192.0, 512.0);
    let mut cloud = Scene::new(4)
        .plane(500, [-2.0, -2.0, 0.5], [4.0, 0.0, 0.0], [0.0, 4.0, 0.0])
        .clutter(200)
        .cloud();
    for p in &mut cloud.points {
        *p += far;
    }
    let found = find(&cloud, ShapeKind::Plane, 1);
    assert_members(&found[0], 0, 500);
}

#[test]
fn does_not_depend_on_the_thread_count() {
    let cloud = Scene::new(5)
        .sphere(300, [0.0, 0.0, 0.0], 1.0)
        .clutter(700)
        .cloud();
    let run = |threads| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| find(&cloud, ShapeKind::Sphere, 3))
    };
    assert_eq!(run(1), run(7));
}

#[test]
fn degenerate_clouds_have_no_shapes() {
    let nan = Point3::new(f32::NAN, 0.0, 0.0);
    let line = (0..50).map(|i| Point3::new(i as f32, 0.0, 0.0)).collect();
    let clouds: [Vec<Point3<f32>>; 5] = [
        vec![],
        vec![Point3::origin()],
        vec![nan; 40],
        vec![Point3::new(1.0, 2.0, 3.0); 40],
        line,
    ];
    for points in clouds {
        let n = points.len();
        let cloud = PointCloud::new(points)
            .with_normals(vec![Vector3::z(); n])
            .unwrap();
        for kind in [ShapeKind::Plane, ShapeKind::Sphere, ShapeKind::Cylinder] {
            let found = segment_shapes(&cloud, &ShapeSearch::new(kind, 0.1)).unwrap();
            assert_eq!(found, [], "{kind:?} in {n} points");
        }
    }
}

#[test]
fn non_finite_points_are_ignored() {
    let mut cloud = Scene::new(6)
        .plane(301, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        .cloud();
    cloud.points[7].y = f32::NAN;
    cloud.points[8].z = f32::INFINITY;
    let found = find(&cloud, ShapeKind::Plane, 1);
    assert_eq!(found[0].inliers.len(), 299);
    assert!(!found[0].inliers.contains(&7) && !found[0].inliers.contains(&8));
}

#[test]
fn rejects_bad_parameters() {
    let cloud = PointCloud::new(vec![Point3::origin(); 5]);
    let good = ShapeSearch::new(ShapeKind::Sphere, 0.1);
    let bad = [
        ShapeSearch::new(ShapeKind::Plane, 0.0),
        ShapeSearch::new(ShapeKind::Plane, f32::NAN),
        // No normals.
        ShapeSearch::new(ShapeKind::Cylinder, 0.1),
        ShapeSearch {
            confidence: 1.0,
            ..good.clone()
        },
        ShapeSearch {
            radius_range: (2.0, 1.0),
            ..good.clone()
        },
        ShapeSearch {
            radius_range: (f32::NAN, 1.0),
            ..good
        },
    ];
    for search in bad {
        assert!(segment_shapes(&cloud, &search).is_err(), "{search:?}");
    }
}

#[test]
fn distance_is_to_the_surface() {
    let p = Point3::new(3.0, 4.0, 12.0);
    let plane = Shape::Plane {
        normal: Vector3::z(),
        d: -2.0,
    };
    let sphere = Shape::Sphere {
        center: Point3::origin(),
        radius: 15.0,
    };
    let cylinder = Shape::Cylinder {
        point: Point3::new(0.0, 0.0, 7.0),
        axis: Vector3::z(),
        radius: 1.0,
    };
    assert_eq!(plane.distance(&p), 10.0);
    assert_eq!(sphere.distance(&p), 2.0);
    assert_eq!(cylinder.distance(&p), 4.0);
}
