//! `render_mesh` against OpenCV 5.1.0's `triangleRasterize`.
//!
//! The scene is a sphere (rings of longitude and latitude) that a floor of two
//! triangles cuts through, seen from an oblique camera with a vertical field of
//! view of 50 degrees, 161 x 120 pixels, depth range 0.5 to 20. OpenCV got the
//! view matrix with its second and third rows negated, because it looks along
//! -z with y up.

use cv_core::CameraIntrinsicsF32;
use cv_core::mesh::TriangleMesh;
use cv_rendering::{
    Camera, Faces, MeshImage, MeshStyle, Shading, draw_mesh, render_mesh, render_mesh_depth,
};
use nalgebra::{Matrix3x4, Point3};
use std::f64::consts::PI;

const WIDTH: usize = 161;
const HEIGHT: usize = 120;

fn scene() -> TriangleMesh {
    let n = 12;
    let mut mesh = TriangleMesh::new();
    let mut colors = Vec::new();
    let mut add = |p: [f64; 3], c: [f64; 3]| {
        mesh.vertices.push(Point3::from(p).cast::<f32>());
        colors.push(Point3::from(c).cast::<f32>());
    };
    for i in 0..=n {
        for j in 0..2 * n {
            let (down, around) = (i as f64 / n as f64, j as f64 / (2 * n) as f64);
            let (t, p) = (PI * down, 2.0 * PI * around);
            add(
                [t.sin() * p.cos(), t.sin() * p.sin(), t.cos()],
                [down, around, 1.0 - down],
            );
        }
    }
    add([-3.0, -3.0, 0.4], [1.0, 0.0, 0.0]);
    add([3.0, -3.0, 0.4], [0.0, 1.0, 0.0]);
    add([3.0, 3.0, 0.4], [0.0, 0.0, 1.0]);
    add([-3.0, 3.0, 0.4], [1.0, 1.0, 1.0]);
    for i in 0..n {
        for j in 0..2 * n {
            let (a, b) = (i * 2 * n + j, i * 2 * n + (j + 1) % (2 * n));
            mesh.faces.push([a, a + 2 * n, b + 2 * n]);
            mesh.faces.push([a, b + 2 * n, b]);
        }
    }
    let floor = (n + 1) * 2 * n;
    mesh.faces.push([floor, floor + 1, floor + 2]);
    mesh.faces.push([floor, floor + 2, floor + 3]);
    mesh.colors = Some(colors);
    mesh
}

/// At the origin, looking along `+z`.
fn camera(width: usize, height: usize, focal: f32) -> Camera {
    let (cx, cy) = (width as f32 / 2.0 - 0.5, height as f32 / 2.0 - 0.5);
    let intrinsics = CameraIntrinsicsF32::new(focal, focal, cx, cy, width as u32, height as u32);
    let mut camera = Camera::from(intrinsics);
    (camera.near, camera.far) = (0.5, 20.0);
    camera
}

fn oblique() -> Camera {
    let mut camera = camera(WIDTH, HEIGHT, 128.670_42);
    camera.view_matrix = Matrix3x4::new(
        0.9023934,
        -0.24903648,
        -0.3516631,
        0.21,
        0.1319086,
        0.93655574,
        -0.32475144,
        -0.13,
        0.41022703,
        0.24666618,
        0.8779918,
        3.37,
    );
    camera
}

#[test]
fn renders_what_opencv_renders() {
    // (shading, faces, pixels drawn, sum of their depths, sums of the
    // channels). RASTERIZE_CULLING_CW is `Front`: OpenCV names the order after
    // its vertical flip.
    let cases = [
        (
            Shading::Smooth,
            Faces::Both,
            18098,
            62506.93570971489,
            [10498.785606395453, 6814.49511445226, 8539.205170665868],
        ),
        (
            Shading::Smooth,
            Faces::Front,
            4960,
            12827.989902973175,
            [3777.2168207764626, 2727.3604510192017, 1182.7831871854141],
        ),
        (
            Shading::Smooth,
            Faces::Back,
            18098,
            67813.3318502903,
            [9215.503887336701, 5207.368792471381, 9834.629357278347],
        ),
        (
            Shading::Flat,
            Faces::Both,
            18098,
            62506.93570971489,
            [16720.499993771315, 2644.0000045374036, 1377.5000093877316],
        ),
        (
            Shading::Flat,
            Faces::Back,
            18098,
            67813.3318502903,
            [16895.99999448657, 912.6249993741512, 1201.9999950826168],
        ),
    ];
    let mesh = scene();
    for (shading, faces, drawn, depth, channels) in cases {
        let style = MeshStyle { shading, faces };
        let image = render_mesh(&mesh, &oblique(), style).unwrap();
        let depths = || image.depth.iter().filter(|d| d.is_finite());
        assert_eq!(depths().count(), drawn, "{style:?}");
        // OpenCV interpolates the depth in f32: about 1e-6 a pixel.
        let sum: f64 = depths().map(|&d| d as f64).sum();
        assert!((sum - depth).abs() < 0.02, "{style:?}: {sum}");
        for (k, want) in channels.iter().enumerate() {
            let sum: f64 = image.color.iter().map(|c| c[k] as f64).sum();
            assert!((sum - want).abs() < 1e-3, "{style:?}: {sum}");
        }
        let only_depth = render_mesh_depth(&mesh, &oblique(), faces).unwrap();
        assert_eq!(only_depth, image.depth);
    }

    // Single pixels: depth and colour at (80, 60), (30, 20) and (120, 100).
    let image = render_mesh(&mesh, &oblique(), MeshStyle::default()).unwrap();
    for (x, y, want) in [
        (80, 60, [2.4129057, 0.80486405, 0.5171456, 0.19513592]),
        (30, 20, [2.9858088, 0.74964565, 0.16794246, 0.4182968]),
        (120, 100, [4.9924135, 0.14983368, 0.07359254, 0.7765737]),
    ] {
        let at = y * WIDTH + x;
        let [r, g, b] = image.color[at];
        for (got, want) in [image.depth[at], r, g, b].iter().zip(want) {
            assert!(
                (got - want).abs() < 1e-6 * want.max(1.0),
                "({x}, {y}): {got}, {want}"
            );
        }
    }
}

/// A floor that starts below the camera and passes behind it. OpenCV projects
/// the corners behind the camera to the wrong side.
#[test]
fn triangles_are_cut_at_the_near_plane() {
    let corners = [[-50.0, 1.0, -9.0], [50.0, 1.0, -9.0], [0.0, 1.0, 200.0]];
    let mut mesh = TriangleMesh::with_vertices_and_faces(
        corners.map(Point3::<f32>::from).to_vec(),
        vec![[0, 1, 2]],
    );
    // Blue grows with z, by 1 from the edge behind the camera to the far tip.
    mesh.colors = Some([0.0, 0.0, 1.0].map(|z| Point3::new(1.0, 0.0, z)).to_vec());
    let camera = camera(64, 48, 40.0);
    let image = render_mesh(&mesh, &camera, MeshStyle::default()).unwrap();
    for y in 0..48 {
        for x in 0..64 {
            let at = y * 64 + x;
            let z = 40.0 / (y as f64 - 23.5);
            if z > 0.0 && z < 20.0 {
                assert!((image.depth[at] as f64 - z).abs() < 1e-5, "({x}, {y})");
                let blue = (z + 9.0) / 209.0;
                assert!((image.color[at][2] as f64 - blue).abs() < 1e-6);
                assert!((image.color[at][0] - 1.0).abs() < 1e-6);
            } else {
                assert_eq!(image.depth[at], f32::INFINITY, "({x}, {y})");
            }
        }
    }
}

/// Neighbouring triangles leave no gap between them, and an edge through pixel
/// centres is drawn.
#[test]
fn a_tiled_plane_has_no_holes() {
    let n = 23;
    let mut mesh = TriangleMesh::new();
    for j in 0..=n {
        for i in 0..=n {
            let at = |k: usize| k as f32 / n as f32 * 4.0 - 2.0;
            let wave = ((i * 7 + j * 3) % 5) as f32 * 0.1;
            mesh.vertices.push(Point3::new(at(i), at(j), 2.0 + wave));
        }
    }
    for j in 0..n {
        for i in 0..n {
            let a = j * (n + 1) + i;
            mesh.faces.push([a, a + 1, a + n + 2]);
            mesh.faces.push([a + n + 2, a + n + 1, a]);
        }
    }
    // An edge exactly through a pixel centre leaves a hole at 64 x 64 if the two
    // triangles round it differently.
    let sizes = (0..60).map(|k| (5 * k + 1, 3 * k + 1));
    for (width, height) in sizes.chain([(64, 64), (333, 257)]) {
        let focal = width.max(height) as f32;
        let depth = render_mesh_depth(&mesh, &camera(width, height, focal), Faces::Both);
        let depth = depth.unwrap();
        assert_eq!(depth.len(), width * height);
        let holes: Vec<_> = (depth.iter().enumerate())
            .filter(|(_, d)| !(1.9..2.5).contains(*d))
            .map(|(i, d)| (i % width, i / width, *d))
            .collect();
        assert!(holes.is_empty(), "{width} x {height}: {holes:?}");
    }
}

#[test]
fn draws_only_what_is_nearer() {
    let square = |z: f32, gray: f32| {
        let mut mesh = TriangleMesh::with_vertices_and_faces(
            [
                [-9.0, -9.0, z],
                [9.0, -9.0, z],
                [9.0, 9.0, z],
                [-9.0, 9.0, z],
            ]
            .map(Point3::from)
            .to_vec(),
            vec![[0, 1, 2], [0, 2, 3]],
        );
        mesh.colors = Some(vec![Point3::new(gray, gray, gray); 4]);
        mesh
    };
    let camera = camera(8, 8, 8.0);
    let style = MeshStyle::default();
    let mut image = MeshImage::new(8, 8);
    // Something measured at 1 m in one pixel.
    image.depth[9] = 1.0;
    for (z, gray) in [(3.0, 0.25), (2.0, 0.5), (4.0, 0.75), (25.0, 1.0)] {
        draw_mesh(&square(z, gray), &camera, style, &mut image).unwrap();
    }
    for i in 0..64 {
        let want = if i == 9 { (1.0, 0.0) } else { (2.0, 0.5) };
        assert!((image.depth[i] - want.0).abs() < 1e-6);
        assert!((image.color[i][1] - want.1).abs() < 1e-6);
    }

    let beyond = render_mesh(&square(25.0, 1.0), &camera, style).unwrap();
    assert_eq!(beyond, MeshImage::new(8, 8));
}

#[test]
fn unusable_input() {
    let camera = camera(9, 7, 8.0);
    let style = MeshStyle::default();
    let empty = render_mesh(&TriangleMesh::new(), &camera, style).unwrap();
    assert_eq!(empty, MeshImage::new(9, 7));

    let mut mesh = scene();
    // One bad vertex takes its own triangles only; a point and a line are not
    // drawn.
    let good = Point3::new(0.0, 0.0, 3.0);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for axis in 0..3 {
            let mut p = good;
            p[axis] = bad;
            let vertices = vec![
                p,
                good,
                Point3::new(1.0, 1.0, 3.0),
                Point3::new(1.0, 1.0, -3.0),
            ];
            let faces = vec![[0, 1, 2], [0, 3, 2], [1, 1, 1], [1, 2, 1]];
            let broken = TriangleMesh::with_vertices_and_faces(vertices, faces);
            let depth = render_mesh_depth(&broken, &camera, Faces::Both).unwrap();
            assert!(depth.iter().all(|d| *d == f32::INFINITY));
        }
    }

    let fails = |mesh: &TriangleMesh, camera: &Camera| render_mesh(mesh, camera, style).is_err();
    assert!(!fails(&mesh, &camera));
    let changes: [fn(&mut Camera); 5] = [
        |c| c.focal_length = 0.0,
        |c| c.fy = f32::NAN,
        |c| c.near = 0.0,
        |c| c.far = c.near,
        |c| c.far = f32::NAN,
    ];
    for change in changes {
        let mut camera = camera.clone();
        change(&mut camera);
        assert!(fails(&mesh, &camera));
    }
    let mut other_size = MeshImage::new(7, 9);
    assert!(draw_mesh(&mesh, &camera, style, &mut other_size).is_err());

    mesh.colors.as_mut().unwrap().pop();
    assert!(fails(&mesh, &camera));
    mesh.colors = None;
    assert!(!fails(&mesh, &camera));
    mesh.faces.push([0, 1, mesh.vertices.len()]);
    assert!(fails(&mesh, &camera));
}
