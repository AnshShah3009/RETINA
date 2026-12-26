//! Edge collapse must keep the surface, not only reach the number of faces.
//!
//! Collapsing the edges in the order of their original length merged a regular
//! mesh into one growing hub: half of a flat grid disappeared.

use cv_3d::mesh::TriangleMesh;
use cv_3d::mesh::processing::simplify_edge_collapse;
use nalgebra::Point3;
use std::collections::HashMap;

/// A grid of `n x n` vertices at the height `z(x, y)`.
fn height_field(n: usize, z: impl Fn(f32, f32) -> f32) -> TriangleMesh {
    let vertices = (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f32, (i / n) as f32);
            Point3::new(x, y, z(x, y))
        })
        .collect();
    let faces = (0..n * (n - 1))
        .filter(|a| a % n != n - 1)
        .flat_map(|a| [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]])
        .collect();
    TriangleMesh::with_vertices_and_faces(vertices, faces)
}

/// An octahedron, subdivided `levels` times and pushed out to the unit sphere.
fn ball(levels: usize) -> TriangleMesh {
    let mut vertices: Vec<Point3<f32>> = [
        [1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ]
    .map(Point3::from)
    .to_vec();
    let mut faces = Vec::new();
    for (a, b) in [(0, 2), (2, 1), (1, 3), (3, 0)] {
        faces.push([a, b, 4]);
        faces.push([b, a, 5]);
    }
    for _ in 0..levels {
        let mut middles = HashMap::new();
        let mut next = Vec::new();
        for [a, b, c] in faces {
            let [ab, bc, ca] = [(a, b), (b, c), (c, a)].map(|(p, q): (usize, usize)| {
                *middles.entry((p.min(q), p.max(q))).or_insert_with(|| {
                    let sum = vertices[p].coords + vertices[q].coords;
                    vertices.push(Point3::from(sum.normalize()));
                    vertices.len() - 1
                })
            });
            next.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        faces = next;
    }
    TriangleMesh::with_vertices_and_faces(vertices, faces)
}

/// How many triangles use each edge.
fn edge_uses(mesh: &TriangleMesh) -> HashMap<(usize, usize), usize> {
    let mut uses = HashMap::new();
    for f in &mesh.faces {
        for k in 0..3 {
            let (a, b) = (f[k], f[(k + 1) % 3]);
            *uses.entry((a.min(b), a.max(b))).or_insert(0) += 1;
        }
    }
    uses
}

fn assert_all_vertices_used(mesh: &TriangleMesh) {
    let mut used: Vec<usize> = mesh.faces.iter().flatten().copied().collect();
    used.sort_unstable();
    used.dedup();
    assert_eq!(used, (0..mesh.vertices.len()).collect::<Vec<_>>());
}

/// Open3D's `simplify_quadric_decimation` keeps the area of 361 as well.
#[test]
fn a_flat_square_stays_a_flat_square() {
    for ratio in [0.5, 0.1, 0.01] {
        let mut mesh = height_field(20, |_, _| 0.0);
        simplify_edge_collapse(&mut mesh, ratio);
        assert_eq!(mesh.faces.len(), (722.0 * ratio) as usize);
        assert!((mesh.surface_area() - 361.0).abs() < 0.01, "ratio {ratio}");
        let (lo, hi) = mesh.bounds();
        assert!((lo - Point3::origin()).norm() < 1e-3);
        assert!((hi - Point3::new(19.0, 19.0, 0.0)).norm() < 1e-3);
        for n in mesh.compute_face_normals() {
            assert!(n.z > 0.999, "ratio {ratio}: a triangle is turned over");
        }
        assert_all_vertices_used(&mesh);
    }
}

/// z = 3 sin(x/5) cos(y/5) on 50 x 50 vertices has the area 2606. At half the
/// faces Open3D 0.20 is off by 0.0099 on average and 0.041 at most.
#[test]
fn a_curved_height_field_is_not_folded() {
    let z = |x: f32, y: f32| 3.0 * (x / 5.0).sin() * (y / 5.0).cos();
    let full = height_field(50, z);
    let mut mesh = full.clone();
    simplify_edge_collapse(&mut mesh, 0.5);
    assert_eq!(mesh.faces.len(), 2401);
    let (want, area) = (full.surface_area(), mesh.surface_area());
    assert!((area - want).abs() < 0.002 * want, "{area}, not {want}");
    assert!(mesh.compute_face_normals().iter().all(|n| n.z > 0.0));
    // Straight down, the new surface is at the height of the function.
    let (mut sum, mut worst) = (0.0, 0.0f32);
    for v in &mesh.vertices {
        let off = (v.z - z(v.x, v.y)).abs();
        sum += off;
        worst = worst.max(off);
    }
    let mean = sum / mesh.vertices.len() as f32;
    assert!(
        mean < 0.01 && worst < 0.05,
        "off by {mean}, at most {worst}"
    );
    let mut valence = vec![0; mesh.vertices.len()];
    mesh.faces.iter().flatten().for_each(|&v| valence[v] += 1);
    assert!(valence.into_iter().max() <= Some(16));
}

#[test]
fn a_ball_stays_closed_and_faces_outwards() {
    // 8192 faces, and as many in a ball a hundred metres away.
    for (ratio, tolerance) in [(0.1, 0.01), (0.02, 0.05)] {
        for shift in [0.0, 100.0] {
            let mut mesh = ball(5);
            mesh.vertices.iter_mut().for_each(|v| v.x += shift);
            let want = mesh.surface_area();
            simplify_edge_collapse(&mut mesh, ratio);
            assert_eq!(mesh.faces.len(), (8192.0 * ratio) as usize / 2 * 2);
            assert!((mesh.surface_area() - want).abs() < tolerance * want);
            assert!(edge_uses(&mesh).values().all(|&n| n == 2));
            for (n, f) in mesh.compute_face_normals().iter().zip(&mesh.faces) {
                let out = mesh.vertices[f[0]] - Point3::new(shift, 0.0, 0.0);
                assert!(n.dot(&out) > 0.5, "ratio {ratio}: a triangle faces inwards");
            }
            assert_all_vertices_used(&mesh);
        }
    }
    // It cannot get flatter than a tetrahedron.
    let mut mesh = ball(2);
    simplify_edge_collapse(&mut mesh, 0.0);
    assert!(
        (4..=8).contains(&mesh.faces.len()),
        "{} faces",
        mesh.faces.len()
    );
    assert!(edge_uses(&mesh).values().all(|&n| n == 2));
}

/// The corners of a cube cost the most, so they are left when little else is.
#[test]
fn a_cube_keeps_its_corners() {
    let mut mesh = TriangleMesh::new();
    // Six flat grids of 5 x 5 vertices, joined at the edges.
    let mut index = HashMap::new();
    for axis in 0..3 {
        for side in [0i32, 4] {
            let mut corner = |a: i32, b: i32| {
                let mut p = [0; 3];
                p[axis] = side;
                p[(axis + 1) % 3] = a;
                p[(axis + 2) % 3] = b;
                *index.entry(p).or_insert_with(|| {
                    mesh.vertices.push(Point3::from(p.map(|c| c as f32)));
                    mesh.vertices.len() - 1
                })
            };
            for a in 0..4 {
                for b in 0..4 {
                    let q = [
                        corner(a, b),
                        corner(a + 1, b),
                        corner(a + 1, b + 1),
                        corner(a, b + 1),
                    ];
                    let [p, q, r, s] = if side == 0 {
                        [q[0], q[3], q[2], q[1]]
                    } else {
                        q
                    };
                    mesh.faces.extend([[p, q, r], [p, r, s]]);
                }
            }
        }
    }
    simplify_edge_collapse(&mut mesh, 12.0 / 192.0);
    assert_eq!((mesh.faces.len(), mesh.vertices.len()), (12, 8));
    assert!((mesh.surface_area() - 96.0).abs() < 1e-3);
    for v in &mesh.vertices {
        assert!(v.iter().all(|c| c.min(4.0 - c).abs() < 1e-3), "{v:?}");
    }
}

/// Two sheets that share one vertex must not grow together, nor must the rims
/// of a strip.
#[test]
fn nothing_is_glued_together() {
    // A ring of 12 quads, one cell wide: collapsing across it would pinch it.
    let mut mesh = TriangleMesh::new();
    for i in 0..12 {
        let angle = i as f32 * std::f32::consts::TAU / 12.0;
        for z in [0.0, 0.3] {
            mesh.vertices.push(Point3::new(angle.cos(), angle.sin(), z));
        }
        let (a, b) = (2 * i, (2 * i + 2) % 24);
        mesh.faces.extend([[a, b, b + 1], [a, b + 1, a + 1]]);
    }
    simplify_edge_collapse(&mut mesh, 0.0);
    let uses = edge_uses(&mesh);
    assert!(uses.values().all(|&n| n <= 2));
    // Still a ring: vertices - edges + faces = 0, with two rims.
    let euler = mesh.vertices.len() + mesh.faces.len();
    assert_eq!(euler, uses.len());
    assert!(uses.values().filter(|&&n| n == 1).count() >= 6);
}

#[test]
fn colors_follow_the_vertices() {
    // Red grows from 0 to 1 along x, so everywhere red = x / 9.
    let mut mesh = height_field(10, |_, _| 0.0);
    let red = |v: &Point3<f32>| Point3::new(v.x / 9.0, 0.0, 0.0);
    mesh.colors = Some(mesh.vertices.iter().map(red).collect());
    simplify_edge_collapse(&mut mesh, 0.6);
    let colors = mesh.colors.as_ref().unwrap();
    assert_eq!(colors.len(), mesh.vertices.len());
    for (color, v) in colors.iter().zip(&mesh.vertices) {
        assert!((color.x - v.x / 9.0).abs() < 0.06, "{color:?} at {v:?}");
    }

    let mut mesh = height_field(10, |_, _| 0.0);
    mesh.colors = Some(vec![Point3::origin(); 3]);
    simplify_edge_collapse(&mut mesh, 0.5);
    assert_eq!(mesh.colors, None);
}

/// A ring with a triangle for a cross section. Its three corners share no face,
/// so merging two of them would press the ring flat there.
#[test]
fn a_thin_ring_is_not_pinched() {
    let (around, across) = (60, 3);
    let turn = |i: usize, n: usize| (std::f32::consts::TAU * i as f32 / n as f32).sin_cos();
    let vertices = (0..around * across)
        .map(|v| {
            let ((s, c), (t, r)) = (turn(v / across, around), turn(v % across, across));
            let radius = 1.0 + 0.02 * r;
            Point3::new(radius * c, radius * s, 0.02 * t)
        })
        .collect();
    let at = |i: usize, k: usize| i % around * across + k % across;
    let faces = (0..around * across)
        .flat_map(|v| {
            let (i, k) = (v / across, v % across);
            let (a, b, c, d) = (at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1));
            [[a, b, c], [a, c, d]]
        })
        .collect();
    let mut mesh = TriangleMesh::with_vertices_and_faces(vertices, faces);
    simplify_edge_collapse(&mut mesh, 0.2);
    assert_eq!(mesh.faces.len(), 72);
    assert!(edge_uses(&mesh).values().all(|&n| n == 2));
    // Still a ring: V - E + F = 0.
    assert_eq!(2 * mesh.vertices.len(), mesh.faces.len());
}
