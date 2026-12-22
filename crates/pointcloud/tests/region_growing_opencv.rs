//! `region_growing` against the rule of OpenCV 5's `RegionGrowing3D`.
//!
//! `RegionGrowing3D` has no Python binding, so the references come from the
//! loop in OpenCV's region_growing_3d.cpp written out in Python, fed with
//! OpenCV 5.1.0's `normalEstimate` (normals and curvatures) and SciPy's k
//! nearest neighbours, on the clouds in `clouds`. Each region is given by its
//! size and the sum of its indices.

mod clouds;

use clouds::{cube, torus};
use cv_core::PointCloud;
use cv_pointcloud::{RegionGrowing, estimate_normals, region_growing};
use nalgebra::{Point3, Vector3};

fn with_normals(points: Vec<Point3<f32>>, k: usize) -> PointCloud {
    let mut cloud = PointCloud::new(points);
    estimate_normals(&mut cloud, k);
    // The sign must not matter.
    for n in cloud.normals.as_mut().unwrap().iter_mut().step_by(3) {
        *n = -*n;
    }
    cloud
}

fn summary(cloud: &PointCloud, options: &RegionGrowing) -> Vec<(usize, usize)> {
    let regions = region_growing(cloud, options).unwrap();
    assert!(regions.is_sorted_by_key(|r| std::cmp::Reverse(r.len())));
    let mut seen = vec![false; cloud.len()];
    for &i in regions.iter().flatten() {
        assert!(!seen[i], "point {i} is in two regions");
        seen[i] = true;
    }
    let mut summary: Vec<_> = regions.iter().map(|r| (r.len(), r.iter().sum())).collect();
    summary.sort_unstable_by(|a, b| b.cmp(a));
    summary
}

fn options(max_angle: f32, max_curvature: f32, min_size: usize) -> RegionGrowing {
    RegionGrowing {
        neighbors: 12,
        max_angle,
        max_curvature,
        min_size,
        ..RegionGrowing::default()
    }
}

#[test]
fn cube_falls_into_its_faces() {
    let cloud = with_normals(cube(1500, 3).0, 12);
    assert_eq!(
        summary(&cloud, &options(0.35, 0.02, 20)),
        [
            (187, 153028),
            (186, 125829),
            (181, 140011),
            (181, 132533),
            (181, 128901),
            (179, 138148)
        ]
    );
}

#[test]
fn a_bent_surface_is_one_region_only_if_smooth() {
    let cloud = with_normals(torus(1500, 3).0, 12);
    assert_eq!(summary(&cloud, &options(0.35, 0.02, 20)), [(1474, 1105707)]);
    assert_eq!(
        summary(&cloud, &options(0.35, f32::INFINITY, 20)),
        [(1500, 1124250)]
    );
    let flat = RegionGrowing {
        smooth: false,
        ..options(0.2, 0.05, 5)
    };
    let regions = summary(&cloud, &flat);
    assert_eq!(regions.len(), 112);
    assert_eq!(regions[..3], [(34, 22660), (23, 17001), (21, 14868)]);
}

#[test]
fn size_limits_leave_out_only_the_regions_outside() {
    let line = |x: f32, count: usize| (0..count).map(move |i| Point3::new(x, i as f32, 0.0));
    let points: Vec<_> = line(0.0, 30)
        .chain(line(100.0, 20))
        .chain(line(200.0, 10))
        .collect();
    let normals = vec![Vector3::z(); points.len()];
    let cloud = PointCloud::new(points).with_normals(normals).unwrap();
    let limited = RegionGrowing {
        neighbors: 3,
        min_size: 11,
        max_size: 29,
        ..RegionGrowing::default()
    };
    let regions = region_growing(&cloud, &limited).unwrap();
    assert_eq!(regions, [(30..50).collect::<Vec<_>>()]);
}

#[test]
fn degenerate_input() {
    let defaults = RegionGrowing::default();
    let mut cloud = PointCloud::new(Vec::new());
    assert!(region_growing(&cloud, &defaults).is_err(), "no normals");
    cloud.normals = Some(Vec::new());
    assert!(region_growing(&cloud, &defaults).unwrap().is_empty());

    let mut cloud = PointCloud::new(vec![Point3::origin(); 4])
        .with_normals(vec![Vector3::z(); 4])
        .unwrap();
    cloud.points[1].x = f32::NAN;
    cloud.normals.as_mut().unwrap()[2] = Vector3::zeros();
    assert_eq!(region_growing(&cloud, &defaults).unwrap(), [[0, 3]]);

    let one = PointCloud::new(vec![Point3::origin()])
        .with_normals(vec![Vector3::z()])
        .unwrap();
    assert_eq!(region_growing(&one, &defaults).unwrap(), [[0]]);

    cloud.normals.as_mut().unwrap().pop();
    assert!(region_growing(&cloud, &defaults).is_err(), "3 normals of 4");
    for bad in [
        options(-0.1, 0.1, 1),
        options(1.6, 0.1, 1),
        options(f32::NAN, 0.1, 1),
        options(0.1, -0.1, 1),
        options(0.1, f32::NAN, 1),
    ] {
        assert!(region_growing(&one, &bad).is_err(), "{bad:?}");
    }
}
