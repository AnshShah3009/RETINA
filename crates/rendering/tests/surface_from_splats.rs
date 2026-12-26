//! Depth and meshes of splats whose surface is known in closed form.

use cv_rendering::gaussian_splatting::{
    Camera, DifferentiableRasterizer, Gaussian, GaussianCloud, GaussianRasterizer,
    SplatMeshOptions, mesh_from_splats,
};
use nalgebra::{Matrix3, Point3, Rotation3, UnitQuaternion, Vector3, Vector4};

const UPRIGHT: Vector4<f32> = Vector4::new(0.0, 0.0, 0.0, 1.0);

fn quaternion(q: UnitQuaternion<f32>) -> Vector4<f32> {
    q.into_inner().coords
}

/// Opaque flat splats on a ball around the origin, like the shingles of a roof.
fn ball(radius: f32, count: usize) -> GaussianCloud {
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    let spacing = radius * (4.0 * std::f32::consts::PI / count as f32).sqrt();
    let splats = (0..count).map(|i| {
        let y = 1.0 - (2 * i + 1) as f32 / count as f32;
        let r = (1.0 - y * y).sqrt();
        let angle = golden * i as f32;
        let normal = Vector3::new(r * angle.cos(), y, r * angle.sin());
        let turn = Rotation3::rotation_between(&Vector3::z(), &normal);
        let turn = turn.unwrap_or(Rotation3::from_axis_angle(
            &Vector3::x_axis(),
            std::f32::consts::PI,
        ));
        let mut splat = Gaussian::new(
            Point3::from(normal * radius),
            Vector3::repeat(1.0),
            quaternion(UnitQuaternion::from_rotation_matrix(&turn)),
            normal.map(|v| 0.5 + 0.5 * v),
        );
        // `Gaussian::new` limits the scale to 1e-4, too thick for a small ball.
        splat.scale = Vector3::new(0.6, 0.6, 0.01) * spacing;
        splat.with_opacity(0.95)
    });
    GaussianCloud::from_gaussians(splats.collect())
}

/// Cameras at the corners of an icosahedron, looking at the origin.
fn cameras(distance: f32) -> Vec<Camera> {
    let g = (1.0 + 5f32.sqrt()) / 2.0;
    let mut corners = Vec::new();
    for (a, b) in [(1.0, g), (1.0, -g), (-1.0, g), (-1.0, -g)] {
        corners.extend([[0.0, a, b], [a, b, 0.0], [b, 0.0, a]].map(Vector3::from));
    }
    let look = |corner: Vector3<f32>| {
        let center = corner.normalize() * distance;
        let forward = -center.normalize();
        let right = Vector3::y().cross(&forward).normalize();
        let axes = Matrix3::from_columns(&[right, forward.cross(&right), forward]);
        let pose = cv_core::Pose::new(axes.cast(), center.cast());
        // The default range for a distance of 3.
        Camera::new(Point3::origin(), UPRIGHT, 110.0, 96, 96)
            .with_pose(&pose)
            .with_depth_range(distance / 300.0, distance / 0.03)
    };
    corners.into_iter().map(look).collect()
}

/// Largest and mean distance of the vertices from the ball, by the radius.
fn errors(vertices: &[Point3<f32>], radius: f32) -> (f32, f32) {
    let error = |p: &Point3<f32>| (p.coords.norm() - radius).abs() / radius;
    let max = vertices.iter().map(error).fold(0.0, f32::max);
    (
        max,
        vertices.iter().map(error).sum::<f32>() / vertices.len() as f32,
    )
}

#[test]
fn a_tilted_splat_is_a_tilted_plane() {
    // A disc turned by 50 degrees about the vertical axis. On its plane,
    // z = 2 + x tan(50), with x = z (u - 32) / 100.
    let tilt = 50f32.to_radians();
    let turn = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), -tilt);
    let disc = Gaussian::new(
        Point3::new(0.0, 0.0, 2.0),
        Vector3::new(0.3, 0.3, 1e-4),
        quaternion(turn),
        Vector3::repeat(0.5),
    );
    let cloud = GaussianCloud::from_gaussians(vec![disc.with_opacity(0.99)]);
    let camera = Camera::new(Point3::origin(), UPRIGHT, 100.0, 65, 65);
    let mut rasterizer = GaussianRasterizer::new(camera, 16, 16);
    rasterizer.camera.cx = 32.0;
    rasterizer.camera.cy = 32.0;
    let depth = rasterizer.render_surface_depth(&cloud);
    for u in 27..=37 {
        let slope = (u as f32 - 32.0) / 100.0;
        let expected = 2.0 / (1.0 - slope * tilt.tan());
        let found = depth[32 * 65 + u];
        // The depth is linear in the pixel, the plane is not: the second order
        // term is 2 (slope tan)^2, at most 0.0071 here.
        let curvature = 2.0 * (slope * tilt.tan()).powi(2);
        assert!(
            (found - expected).abs() < 1.2 * curvature + 1e-3,
            "column {u}: {found} instead of {expected}"
        );
    }
    // The depth of the centre alone would be off by 0.11 at the last column.
    assert!((depth[32 * 65 + 37] - 2.0).abs() > 0.1);
}

#[test]
fn depth_is_that_of_the_splat_that_hides_the_rest() {
    let wall = |z: f32, opacity: f32| {
        Gaussian::new(
            Point3::new(0.0, 0.0, z),
            Vector3::new(5.0, 5.0, 1e-3),
            UPRIGHT,
            Vector3::repeat(0.5),
        )
        .with_opacity(opacity)
    };
    let camera = Camera::new(Point3::origin(), UPRIGHT, 100.0, 33, 33);
    let depth = |splats: Vec<Gaussian>| {
        let rasterizer = GaussianRasterizer::new(camera.clone(), 16, 16);
        rasterizer.render_surface_depth(&GaussianCloud::from_gaussians(splats))[16 * 33 + 16]
    };
    // A thin veil in front of an opaque wall: the wall, not a mean of both.
    assert!((depth(vec![wall(3.0, 0.95), wall(1.0, 0.2)]) - 3.0).abs() < 1e-3);
    // 0.8 * 0.7 of the light passes the first two, 0.8 * 0.7 * 0.6 the third.
    let veils = vec![
        wall(1.0, 0.2),
        wall(2.0, 0.3),
        wall(3.0, 0.4),
        wall(4.0, 0.9),
    ];
    assert!((depth(veils) - 3.0).abs() < 1e-3);
    // Less than half covered is empty.
    assert_eq!(depth(vec![wall(1.0, 0.2), wall(2.0, 0.3)]), 0.0);
}

#[test]
fn mesh_of_a_ball_is_a_ball() {
    let mesh = mesh_from_splats(
        &ball(1.0, 1500),
        &cameras(3.0),
        &SplatMeshOptions::new(0.04),
    );
    let mesh = mesh.unwrap();
    let (max, mean) = errors(&mesh.vertices, 1.0);
    println!(
        "{} vertices, {} faces, error max {max:.4}, mean {mean:.4}",
        mesh.num_vertices(),
        mesh.num_faces()
    );
    // Open3D 0.20 (UniformTSDFVolume) makes a mesh with a mean error of 0.0087,
    // a maximum of 0.0353 and 1.042 times the area of the ball from the same
    // depth images. Both are too large because the distance of a voxel behind
    // the surface is measured along the view, not to the nearest surface.
    assert!(mean < 0.0095 && max < 0.036);
    assert!((mesh.surface_area() / (4.0 * std::f32::consts::PI) - 1.0).abs() < 0.045);
    // Closed: V - E + F = 2 with E = 3 F / 2.
    let (v, f) = (mesh.num_vertices() as i64, mesh.num_faces() as i64);
    assert_eq!(2 * v - f, 4);

    let (normals, colors) = (mesh.normals.unwrap(), mesh.colors.unwrap());
    let mut agreements = Vec::new();
    let mut color_error = 0.0;
    for ((p, n), c) in mesh.vertices.iter().zip(&normals).zip(&colors) {
        let out = p.coords.normalize();
        agreements.push(n.dot(&out));
        color_error += (c.coords - out.map(|v| 0.5 + 0.5 * v)).norm() / v as f32;
    }
    agreements.sort_by(f32::total_cmp);
    let (worst, low) = (agreements[0], agreements[agreements.len() / 100]);
    println!("normals: worst {worst:.4}, 1 % {low:.4}; colour error {color_error:.4}");
    // Open3D: 0.546 and 0.887. Slivers of the marching cubes tilt some normals.
    assert!(worst > 0.5 && low > 0.88);
    assert!(color_error < 0.05);
}

/// The unit of a reconstruction from photographs is arbitrary.
#[test]
fn mesh_does_not_depend_on_the_unit() {
    let mesh = |scale: f32| {
        let options = SplatMeshOptions::new(0.08 * scale);
        mesh_from_splats(&ball(scale, 600), &cameras(3.0 * scale), &options).unwrap()
    };
    let reference = mesh(1.0);
    assert!(reference.num_faces() > 1000);
    for scale in [0.001, 50.0] {
        let scaled = mesh(scale);
        let ratio = scaled.num_faces() as f32 / reference.num_faces() as f32;
        assert!(
            (ratio - 1.0).abs() < 0.01,
            "{ratio} of the faces at {scale}"
        );
        let (max, mean) = errors(&scaled.vertices, scale);
        // Open3D from the same depth images: 0.0532 and 0.0156.
        assert!(max < 0.054 && mean < 0.0175, "{max} {mean} at {scale}");
    }
}

/// Rounding grows with the distance from the origin and must not open cracks.
#[test]
fn mesh_far_from_the_origin_is_closed() {
    for offset in [0.0, 300.0, 1000.0] {
        let shift = Vector3::new(offset, -0.7 * offset, 0.4 * offset);
        let mut cloud = ball(1.0, 600);
        for splat in &mut cloud.gaussians {
            splat.position += shift;
        }
        let mut cameras = cameras(3.0);
        for camera in &mut cameras {
            let pose = cv_core::Pose::new(
                camera
                    .view_matrix
                    .fixed_view::<3, 3>(0, 0)
                    .transpose()
                    .cast(),
                (camera.center().coords + shift).cast(),
            );
            *camera = camera.clone().with_pose(&pose);
        }
        let mesh = mesh_from_splats(&cloud, &cameras, &SplatMeshOptions::new(0.08)).unwrap();
        let near: Vec<_> = mesh.vertices.iter().map(|v| v - shift).collect();
        let (max, mean) = errors(&near, 1.0);
        let (v, f) = (mesh.num_vertices() as i64, mesh.num_faces() as i64);
        println!("{offset}: {v} vertices, {f} faces, {max} {mean}");
        assert!(max < 0.054 && mean < 0.0175, "{max} {mean} at {offset}");
        assert_eq!(2 * v - f, 4, "not closed at {offset}");
    }
}

#[test]
fn stray_splats_and_far_surfaces_are_left_out() {
    let mut cloud = ball(1.0, 800);
    cloud.push(
        Gaussian::new(
            Point3::new(0.0, 1.45, 0.0),
            Vector3::repeat(0.05),
            UPRIGHT,
            Vector3::repeat(1.0),
        )
        .with_opacity(0.99),
    );
    let mut options = SplatMeshOptions::new(0.06);
    let far = |p: &Point3<f32>| p.coords.norm() > 1.2;
    let with = |options: &SplatMeshOptions| {
        mesh_from_splats(&cloud, &cameras(3.0), options)
            .unwrap()
            .vertices
    };
    assert!(!with(&options).iter().any(far));
    options.min_part = 0;
    assert!(with(&options).iter().any(far));
    options.max_depth = 1.5;
    assert!(with(&options).is_empty());

    options.max_depth = 0.0;
    assert!(mesh_from_splats(&cloud, &cameras(3.0), &options).is_err());
    assert!(mesh_from_splats(&cloud, &cameras(3.0), &SplatMeshOptions::new(f32::NAN)).is_err());
    let mut blurred = SplatMeshOptions::new(0.1);
    blurred.footprint_blur = -1.0;
    assert!(mesh_from_splats(&cloud, &cameras(3.0), &blurred).is_err());
    let nothing = mesh_from_splats(
        &GaussianCloud::new(),
        &cameras(3.0),
        &SplatMeshOptions::new(0.1),
    );
    assert_eq!(nothing.unwrap().num_faces(), 0);
}

#[test]
fn footprint_blur_keeps_tiny_splats_and_their_gradient() {
    // A splat 0.05 pixels wide, a third of a pixel from the nearest centres.
    let speck = Gaussian::new(
        Point3::new(0.0033, 0.0033, 1.0),
        Vector3::repeat(0.0005),
        UPRIGHT,
        Vector3::repeat(1.0),
    );
    let cloud = GaussianCloud::from_gaussians(vec![speck.with_opacity(0.8)]);
    let camera = Camera::new(Point3::origin(), UPRIGHT, 100.0, 16, 16);
    let mut rasterizer = DifferentiableRasterizer::new(camera, Vector3::zeros());
    let sum = |r: &DifferentiableRasterizer, cloud: &GaussianCloud| {
        r.render(cloud)
            .color
            .iter()
            .map(|c| f64::from(c.x))
            .sum::<f64>()
    };
    assert!(sum(&rasterizer, &cloud) < 1e-3);

    rasterizer.rasterizer.footprint_blur = 0.3;
    // The integral of the footprint is 2 pi (0.3 + 0.05^2) times the opacity.
    let expected = 0.8 * std::f64::consts::TAU * 0.3025;
    assert!((sum(&rasterizer, &cloud) / expected - 1.0).abs() < 0.03);

    let ones = vec![Vector3::x(); 256];
    let gradient = rasterizer.backward_image(&cloud, &ones).unwrap()[0].clone();
    let numeric = |change: &dyn Fn(&mut Gaussian, f32), step: f32| {
        let at = |step: f32| {
            let mut moved = GaussianCloud::from_gaussians(cloud.gaussians.clone());
            change(&mut moved.gaussians[0], step);
            sum(&rasterizer, &moved)
        };
        ((at(step) - at(-step)) / f64::from(2.0 * step)) as f32
    };
    let by_scale = numeric(&|g, s| g.scale.x += s, 2e-4);
    let by_position = numeric(&|g, s| g.position.x += s, 2e-4);
    assert!((gradient.scale_grad.x / by_scale - 1.0).abs() < 0.03);
    assert!((gradient.position_grad.x - by_position).abs() < 0.03 * by_position.abs() + 0.05);
    assert!(rasterizer.backward_image(&cloud, &ones[1..]).is_err());
}
