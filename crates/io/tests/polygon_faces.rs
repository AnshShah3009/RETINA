//! Splitting polygonal OBJ and PLY faces into triangles: faces with holes,
//! touching corners, and faces with very many corners.
//!
//! Every shape has a known area, and points sampled around it must lie in
//! exactly one triangle if they are inside the polygon and in none otherwise.
//! The area alone would not notice two triangles that overlap by as much as
//! others leave out.

use cv_io::{ObjMesh, TriangleMesh, read_ply_mesh};
use std::fmt::Write;
use std::time::Instant;

type P = [f64; 2];

fn turn(a: P, b: P, c: P) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Twice the area is the sum of the cross products (shoelace formula).
fn area(ring: &[P]) -> f64 {
    (0..ring.len())
        .map(|i| {
            let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
            a[0] * b[1] - b[0] * a[1]
        })
        .sum::<f64>()
        / 2.0
}

/// Even-odd rule. A bridge to a hole is crossed twice, so it does not count.
fn inside(ring: &[P], q: P) -> bool {
    let mut odd = false;
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        if (a[1] > q[1]) != (b[1] > q[1])
            && q[0] < (b[0] - a[0]) * (q[1] - a[1]) / (b[1] - a[1]) + a[0]
        {
            odd = !odd;
        }
    }
    odd
}

fn obj_text(vertices: &[P], face: &[usize]) -> String {
    let mut text = String::new();
    for v in vertices {
        writeln!(text, "v {} {} 0", v[0], v[1]).unwrap();
    }
    text.push('f');
    for i in face {
        write!(text, " {}", i + 1).unwrap();
    }
    text.push('\n');
    text
}

fn obj_mesh(vertices: &[P], face: &[usize]) -> TriangleMesh {
    let text = obj_text(vertices, face);
    ObjMesh::read(text.as_bytes()).unwrap().to_triangle_mesh()
}

fn ply_mesh(vertices: &[P], face: &[usize]) -> TriangleMesh {
    let mut text = format!(
        "ply\nformat ascii 1.0\nelement vertex {}\nproperty float x\nproperty float y\n\
         property float z\nelement face 1\nproperty list uint int vertex_indices\nend_header\n",
        vertices.len()
    );
    for v in vertices {
        writeln!(text, "{} {} 0", v[0], v[1]).unwrap();
    }
    write!(text, "{}", face.len()).unwrap();
    for i in face {
        write!(text, " {i}").unwrap();
    }
    text.push('\n');
    read_ply_mesh(text.as_bytes()).unwrap()
}

/// The triangles of `mesh` tile the polygon `ring` and keep its winding.
fn assert_tiles(mesh: &TriangleMesh, ring: &[P], what: &str) {
    let corner = |i: usize| {
        let v = mesh.vertices[i];
        [v.x as f64, v.y as f64]
    };
    let triangles: Vec<[P; 3]> = mesh.faces.iter().map(|f| f.map(corner)).collect();
    let expected = area(ring);
    let mut total = 0.0;
    for t in &triangles {
        let signed = turn(t[0], t[1], t[2]) / 2.0;
        assert!(signed * expected > 0.0, "{what}: {t:?} is turned over");
        total += signed;
    }
    assert!(
        (total - expected).abs() <= 1e-6 * expected.abs(),
        "{what}: the triangles cover {total}, the polygon {expected}"
    );

    let min = ring
        .iter()
        .fold([f64::MAX; 2], |m, p| [m[0].min(p[0]), m[1].min(p[1])]);
    let max = ring
        .iter()
        .fold([f64::MIN; 2], |m, p| [m[0].max(p[0]), m[1].max(p[1])]);
    // An irrational-looking step keeps the samples off the edges.
    for k in 1..400 {
        let along = |axis: usize, step: f64| {
            min[axis] + (max[axis] - min[axis]) * (k as f64 * step).fract()
        };
        let q = [
            along(0, 0.754_877_666_246_693),
            along(1, 0.569_840_290_998_053),
        ];
        let covered = triangles
            .iter()
            .filter(|t| {
                let s = [0, 1, 2].map(|i| turn(t[i], t[(i + 1) % 3], q) > 0.0);
                s[0] == s[1] && s[1] == s[2]
            })
            .count();
        assert_eq!(
            covered,
            inside(ring, q) as usize,
            "{what}: triangles over {q:?}"
        );
    }
}

fn check(vertices: &[P], face: &[usize], what: &str) -> usize {
    let ring: Vec<P> = face.iter().map(|&i| vertices[i]).collect();
    let mesh = obj_mesh(vertices, face);
    assert_tiles(&mesh, &ring, what);
    assert_eq!(
        ply_mesh(vertices, face).faces,
        mesh.faces,
        "{what}: OBJ and PLY"
    );
    // The same face seen from behind.
    let back: Vec<usize> = face.iter().rev().copied().collect();
    let ring: Vec<P> = back.iter().map(|&i| vertices[i]).collect();
    assert_tiles(
        &obj_mesh(vertices, &back),
        &ring,
        &format!("{what}, reversed"),
    );
    mesh.faces.len()
}

const SQUARE_WITH_HOLE: [P; 8] = [
    [0.0, 0.0],
    [4.0, 0.0],
    [4.0, 4.0],
    [0.0, 4.0],
    [1.0, 1.0],
    [1.0, 3.0],
    [3.0, 3.0],
    [3.0, 1.0],
];

/// OBJ and PLY have no holes, so exporters connect the inner ring to the outer
/// one with an edge that is used twice. The hole used to be filled: area 24
/// instead of 16 - 4 = 12.
#[test]
fn a_hole_joined_by_a_bridge_stays_open() {
    let face = [0, 1, 2, 3, 0, 4, 5, 6, 7, 4];
    assert_eq!(check(&SQUARE_WITH_HOLE, &face, "bridge"), 8);
}

/// The same ring written with separate vertices at equal positions.
#[test]
fn a_bridge_of_duplicated_vertices_stays_open() {
    let ring: Vec<P> = [0, 1, 2, 3, 0, 4, 5, 6, 7, 4]
        .iter()
        .map(|&i| SQUARE_WITH_HOLE[i])
        .collect();
    let face: Vec<usize> = (0..ring.len()).collect();
    assert_eq!(check(&ring, &face, "duplicated bridge"), 8);
}

/// Two holes in an L shape: V + 2 H - 2 triangles for V vertices and H holes.
#[test]
fn two_holes_in_a_concave_outline_stay_open() {
    let vertices = [
        // The L, counter-clockwise, area 8*4 + 4*4 = 48.
        [0.0, 0.0],
        [8.0, 0.0],
        [8.0, 4.0],
        [4.0, 4.0],
        [4.0, 8.0],
        [0.0, 8.0],
        // A 1x1 hole in the right arm and a triangular one in the upper arm.
        [6.0, 1.0],
        [6.0, 2.0],
        [7.0, 2.0],
        [7.0, 1.0],
        [1.0, 5.0],
        [1.0, 7.0],
        [3.0, 6.0],
    ];
    let face = [0, 1, 6, 7, 8, 9, 6, 1, 2, 3, 4, 5, 10, 11, 12, 10, 5];
    assert_eq!(check(&vertices, &face, "two holes"), 13 + 4 - 2);
}

/// A corner listed twice in a row adds nothing, also on a concave face.
#[test]
fn doubled_corners_do_not_change_the_shape() {
    let u: [P; 8] = [
        [0.0, 0.0],
        [4.0, 0.0],
        [4.0, 4.0],
        [3.0, 4.0],
        [3.0, 1.0],
        [1.0, 1.0],
        [1.0, 4.0],
        [0.0, 4.0],
    ];
    let face: Vec<usize> = (0..8).flat_map(|i| [i, i]).collect();
    assert_eq!(check(&u, &face, "doubled corners"), 6);
}

/// Deterministic pseudo-random numbers in 0..1.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f64 / (1u64 << 24) as f64
    }
}

/// Spiky outlines around the origin, with and without a hole in the middle.
#[test]
fn random_outlines_with_a_hole_are_tiled() {
    let mut random = Random(7);
    for case in 0..60 {
        let n = 5 + case;
        // Whole numbers divided by 256 are exact in the f32 of the file.
        let point = |angle: f64, radius: f64| {
            [angle.cos(), angle.sin()].map(|c| (c * radius * 256.0).round() / 256.0)
        };
        let mut vertices: Vec<P> = (0..n)
            .map(|i| {
                let angle = std::f64::consts::TAU * i as f64 / n as f64;
                point(angle, 20.0 + 80.0 * random.next())
            })
            .collect();
        let outline: Vec<usize> = (0..n).collect();
        check(&vertices, &outline, &format!("outline {case}"));

        // The hole is clockwise and starts in the direction of vertex 0, so
        // that the bridge between the two crosses nothing.
        let k = 3 + case % 9;
        vertices.extend((0..k).map(|i| {
            let angle = -std::f64::consts::TAU * i as f64 / k as f64;
            point(angle, 10.0)
        }));
        let mut face = outline;
        face.push(0);
        face.extend(n..n + k);
        face.push(n);
        let triangles = check(&vertices, &face, &format!("outline {case} with a hole"));
        assert_eq!(triangles, n + k);
    }
}

/// Unit squares around the origin, glued together along random edges so that
/// they form a tree. The outline of such a sheet runs through its slits twice,
/// encloses holes, and shares nearly every corner position between several
/// corners. Returns the squares and the outline.
fn sheet(random: &mut Random, squares: usize) -> (Vec<[i64; 2]>, Vec<P>) {
    // Edge k of a square leads to its neighbour k and ends at corner k.
    const NEIGHBOUR: [[i64; 2]; 4] = [[0, -1], [1, 0], [0, 1], [-1, 0]];
    const CORNER: [[i64; 2]; 4] = [[1, 0], [1, 1], [0, 1], [0, 0]];
    type Glued = Vec<([i64; 2], usize)>;
    fn walk(at: [i64; 2], edges: [usize; 2], glued: &Glued, ring: &mut Vec<P>) {
        for k in (edges[0]..edges[1]).map(|k| k % 4) {
            if glued.contains(&(at, k)) {
                let next = [0, 1].map(|i| at[i] + NEIGHBOUR[k][i]);
                // Go on behind the shared edge, which is k + 2 over there.
                walk(next, [k + 3, k + 6], glued, ring);
            } else {
                ring.push([0, 1].map(|i| (at[i] + CORNER[k][i]) as f64));
            }
        }
    }
    let (mut cells, mut glued) = (vec![[0, 0]], Glued::new());
    while cells.len() < squares {
        let from = cells[(random.next() * cells.len() as f64) as usize];
        let k = (random.next() * 4.0) as usize;
        let to = [0, 1].map(|i| from[i] + NEIGHBOUR[k][i]);
        if !cells.contains(&to) {
            cells.push(to);
            glued.push((from, k));
        }
    }
    let mut ring = Vec::new();
    walk([0, 0], [0, 4], &glued, &mut ring);
    (cells, ring)
}

#[test]
fn sheets_with_slits_and_touching_corners_are_tiled() {
    let mut random = Random(3);
    for case in 0..300 {
        let (cells, ring) = sheet(&mut random, 2 + case % 40);
        // A shear keeps the areas and gives diagonals of all directions.
        let shear = |p: P| {
            [
                p[0] + 2.0 * p[1],
                p[1] + (case % 3) as f64 * (p[0] + 2.0 * p[1]),
            ]
        };
        let ring: Vec<P> = ring.into_iter().map(shear).collect();
        let face: Vec<usize> = (0..ring.len()).collect();
        let mesh = obj_mesh(&ring, &face);
        let corner = |i: usize| [mesh.vertices[i].x as f64, mesh.vertices[i].y as f64];
        let triangles: Vec<[P; 3]> = mesh.faces.iter().map(|f| f.map(corner)).collect();
        for t in &triangles {
            assert!(turn(t[0], t[1], t[2]) > 0.0, "case {case}: {t:?}");
        }
        let total: f64 = triangles.iter().map(|t| turn(t[0], t[1], t[2]) / 2.0).sum();
        assert_eq!(total, cells.len() as f64, "case {case}");
        for cell in &cells {
            for q in [
                [0.314159, 0.173205],
                [0.771234, 0.414213],
                [0.236067, 0.828672],
            ] {
                let q = shear([cell[0] as f64 + q[0], cell[1] as f64 + q[1]]);
                let over = |t: &&[P; 3]| (0..3).all(|i| turn(t[i], t[(i + 1) % 3], q) > 0.0);
                let covered = triangles.iter().filter(over).count();
                assert_eq!(covered, 1, "case {case}: triangles over {q:?}");
            }
        }
    }
}

/// Outer corners (i, 2 i^2), inner corners (i, 2 i^2 + 1), beginning in the
/// middle. Nearly every outer corner is convex but blocked by an inner one,
/// which is the worst case for a clipper that starts again after every ear.
/// All coordinates are whole numbers below 2^24 and exact in f32; the area is
/// 2 m - 1.
fn crescent(m: i64) -> Vec<P> {
    let outer = |i: i64| [i as f64, (2 * i * i) as f64];
    let mut ring: Vec<P> = (0..=m).map(outer).collect();
    ring.extend((1 - m..m).rev().map(|i| [i as f64, (2 * i * i + 1) as f64]));
    ring.extend((-m..0).map(outer));
    ring
}

#[test]
fn a_face_with_thousands_of_corners_is_tiled() {
    for m in [25, 2896] {
        let ring = crescent(m);
        assert_eq!(area(&ring), (2 * m - 1) as f64);
        let face: Vec<usize> = (0..ring.len()).collect();
        assert_eq!(check(&ring, &face, "crescent"), 4 * m as usize - 2);
    }
}

/// Twice the corners used to take eight times as long. The two sizes are timed
/// in turn and the fastest of several runs counts, so load from other programs
/// hits both alike; near-linear work gives about 2.
#[test]
fn the_work_does_not_grow_with_the_cube_of_the_corners() {
    let meshes = [500, 1000].map(|m| {
        let ring = crescent(m);
        let face: Vec<usize> = (0..ring.len()).collect();
        ObjMesh::read(obj_text(&ring, &face).as_bytes()).unwrap()
    });
    let mut best = [f64::MAX; 2];
    for _ in 0..7 {
        for (mesh, best) in meshes.iter().zip(&mut best) {
            let start = Instant::now();
            assert_eq!(mesh.to_triangle_mesh().faces.len(), mesh.vertices.len() - 2);
            *best = best.min(start.elapsed().as_secs_f64());
        }
    }
    let ratio = best[1] / best[0];
    assert!(
        ratio < 5.0,
        "twice the corners took {ratio:.1} times as long"
    );
}
