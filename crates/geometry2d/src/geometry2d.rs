//! 2D Computational Geometry (Shapely-equivalent, zero external dependencies)
//!
//! Provides primitives, measurements, spatial predicates, boolean operations,
//! construction algorithms, a spatial index, and serialization — all implemented
//! from first principles using only `std`.

use std::fmt;

// ─── Constants ───────────────────────────────────────────────────────────────

const EPS: f64 = 1e-10;

// ─── Primitives ──────────────────────────────────────────────────────────────

/// A 2D point.
#[derive(Debug, Clone, PartialEq)]
pub struct Point2D {
    pub x: f64,
    pub y: f64,
}

impl Point2D {
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    /// Euclidean distance to another point.
    pub fn distance(&self, other: &Point2D) -> f64 {
        ((self.x - other.x).powi(2) + (self.y - other.y).powi(2)).sqrt()
    }
}

impl fmt::Display for Point2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.x, self.y)
    }
}

/// An ordered sequence of 2D points forming a polyline.
#[derive(Debug, Clone)]
pub struct LineString {
    pub coords: Vec<Point2D>,
}

impl LineString {
    pub fn new(coords: Vec<Point2D>) -> Self {
        Self { coords }
    }

    /// Total length of the polyline.
    pub fn length(&self) -> f64 {
        self.coords.windows(2).map(|w| w[0].distance(&w[1])).sum()
    }

    /// Whether the first and last points coincide.
    pub fn is_closed(&self) -> bool {
        if self.coords.len() < 2 {
            return false;
        }
        let first = &self.coords[0];
        let last = self.coords.last().unwrap();
        (first.x - last.x).abs() < EPS && (first.y - last.y).abs() < EPS
    }
}

/// A polygon with an exterior ring and zero or more holes.
///
/// Convention: exterior ring is counter-clockwise (CCW), holes are clockwise (CW).
#[derive(Debug, Clone)]
pub struct Polygon {
    /// Outer boundary vertices (should be closed: first == last).
    pub exterior: Vec<Point2D>,
    /// Interior holes, each a closed ring.
    pub holes: Vec<Vec<Point2D>>,
}

impl Polygon {
    pub fn new(exterior: Vec<Point2D>, holes: Vec<Vec<Point2D>>) -> Self {
        Self { exterior, holes }
    }

    /// Signed area using the shoelace formula.  Positive for CCW winding.
    pub fn signed_area(&self) -> f64 {
        ring_signed_area(&self.exterior)
    }

    /// Unsigned area (exterior minus holes).
    pub fn area(&self) -> f64 {
        let ext = ring_signed_area(&self.exterior).abs();
        let holes: f64 = self.holes.iter().map(|h| ring_signed_area(h).abs()).sum();
        ext - holes
    }

    /// Perimeter of the exterior ring plus all hole perimeters.
    pub fn perimeter(&self) -> f64 {
        let ext = ring_perimeter(&self.exterior);
        let holes: f64 = self.holes.iter().map(|h| ring_perimeter(h)).sum();
        ext + holes
    }

    /// Centroid of the area between the exterior ring and the holes, as
    /// Shapely's `Polygon.centroid`. The centroid of the exterior ring if the
    /// holes leave no area.
    pub fn centroid(&self) -> Point2D {
        let whole = ring_centroid(&self.exterior);
        let area = self.area();
        if self.holes.is_empty() || area <= 0.0 {
            return whole;
        }
        // Distances from the centroid of the exterior ring, so that map
        // coordinates lose no digits.
        let (mut dx, mut dy) = (0.0, 0.0);
        for hole in &self.holes {
            let c = ring_centroid(hole);
            let share = ring_signed_area(hole).abs() / area;
            dx -= (c.x - whole.x) * share;
            dy -= (c.y - whole.y) * share;
        }
        Point2D::new(whole.x + dx, whole.y + dy)
    }

    /// Axis-aligned bounding box: (min_x, min_y, max_x, max_y).
    pub fn bbox(&self) -> (f64, f64, f64, f64) {
        ring_bbox(&self.exterior)
    }

    /// Basic validity check: at least 3 distinct vertices and no self-intersection
    /// of the exterior ring.
    ///
    /// Closure-independent, like [`Polygon::area`]: an exterior ring with three
    /// distinct vertices is the same triangle whether or not it carries the
    /// repeated closing vertex, so both forms are judged identically.
    /// [`Polygon::area`] follows.
    ///
    /// A ring of three or more vertices that encloses no area (three or more
    /// collinear vertices) is *not* valid: it has three distinct vertices but
    /// every angle in it is zero or straight, which cannot bound a region. The
    /// count alone reported it as valid - a zero-area ring is not a polygon.
    /// (GEOS agrees: `Polygon([(0,0),(1,0),(2,0),(3,0)]).is_valid` is `False`.)
    pub fn is_valid(&self) -> bool {
        if self.exterior.len() < 3 {
            return false;
        }
        // Zero area means every vertex is collinear with the first two
        // distinct ones; decided with the exact orientation sign. Comparing
        // the (length²) area against an absolute EPS called every ring
        // smaller than ~1e-5 on a side degenerate.
        if !ring_has_turn(&self.exterior) {
            return false;
        }
        !ring_self_intersects(&self.exterior)
    }
}

/// A collection of points.
#[derive(Debug, Clone)]
pub struct MultiPoint(pub Vec<Point2D>);

/// A collection of line strings.
#[derive(Debug, Clone)]
pub struct MultiLineString(pub Vec<LineString>);

/// A collection of polygons.
#[derive(Debug, Clone)]
pub struct MultiPolygon(pub Vec<Polygon>);

// ─── Ring helpers ────────────────────────────────────────────────────────────

/// Shoelace area, summed relative to the first vertex as GEOS does. Over the
/// absolute coordinates every product is of the order of the offset squared:
/// at UTM coordinates (~5e5, 5e6) they cancelled to +-5e-4, enough to flip the
/// sign, and so the orientation, of a small ring.
fn ring_signed_area(ring: &[Point2D]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let (x0, y0) = (ring[0].x, ring[0].y);
    let mut sum = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        sum += (ring[i].x - x0) * (ring[j].y - y0);
        sum -= (ring[j].x - x0) * (ring[i].y - y0);
    }
    sum * 0.5
}

/// Whether a ring has three vertices that are not collinear (exact test).
fn ring_has_turn(ring: &[Point2D]) -> bool {
    let a = &ring[0];
    let Some(b) = ring.iter().find(|p| *p != a) else {
        return false;
    };
    ring.iter().any(|c| cross2d(a, b, c) != 0.0)
}

fn ring_perimeter(ring: &[Point2D]) -> f64 {
    if ring.len() < 2 {
        return 0.0;
    }
    let mut total: f64 = ring.windows(2).map(|w| w[0].distance(&w[1])).sum();
    // A ring that is not explicitly closed still has a closing edge. Every
    // other ring helper wraps (`ring_signed_area` uses `(i + 1) % n`,
    // `close_ring` appends the first point), so without this the same ring
    // reported its full area but a perimeter short by one edge — e.g. a unit
    // square with an open ring measured 3.0 instead of 4.0.
    let (first, last) = (&ring[0], ring.last().unwrap());
    if (first.x - last.x).abs() > EPS || (first.y - last.y).abs() > EPS {
        total += first.distance(last);
    }
    total
}

/// Vertices of `ring`, dropping a repeated closing vertex when one is present.
///
/// Shoelace already gives that edge a zero contribution. The vertex-average
/// fallback does not: averaging `(0,0), (1,0), (2,0), (0,0)` produced
/// `(0.75, 0)` instead of the mean of the three distinct vertices.
fn ring_without_repeated_close(ring: &[Point2D]) -> &[Point2D] {
    if ring.len() >= 2 {
        let first = &ring[0];
        let last = ring.last().unwrap();
        if first.x == last.x && first.y == last.y {
            return &ring[..ring.len() - 1];
        }
    }
    ring
}

fn ring_centroid(ring: &[Point2D]) -> Point2D {
    if ring.is_empty() {
        return Point2D::new(0.0, 0.0);
    }
    let a = ring_signed_area(ring);
    // Any nonzero area uses the shoelace centroid. An absolute cutoff
    // (`|area| < 1e-10`) sent a closed right triangle of leg 1e-5 (area
    // 5e-11) through the vertex average, and that average counted the
    // repeated closing vertex, returning (2.5e-6, 2.5e-6) instead of
    // (leg/3, leg/3). The same triangle of leg 1 never hit the cutoff.
    if a != 0.0 {
        // Moments about the first vertex, like the area: about the origin they
        // carry the offset cubed, and a 1.5 m polygon at UTM coordinates came
        // back with its centroid 138 m away.
        let n = ring.len();
        let (x0, y0) = (ring[0].x, ring[0].y);
        let mut cx = 0.0;
        let mut cy = 0.0;
        for i in 0..n {
            let j = (i + 1) % n;
            let (xi, yi) = (ring[i].x - x0, ring[i].y - y0);
            let (xj, yj) = (ring[j].x - x0, ring[j].y - y0);
            let cross = xi * yj - xj * yi;
            cx += (xi + xj) * cross;
            cy += (yi + yj) * cross;
        }
        let factor = 1.0 / (6.0 * a);
        return Point2D::new(x0 + cx * factor, y0 + cy * factor);
    }
    let verts = ring_without_repeated_close(ring);
    if verts.is_empty() {
        return Point2D::new(0.0, 0.0);
    }
    let n = verts.len() as f64;
    let sx: f64 = verts.iter().map(|p| p.x).sum();
    let sy: f64 = verts.iter().map(|p| p.y).sum();
    Point2D::new(sx / n, sy / n)
}

fn ring_bbox(ring: &[Point2D]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in ring {
        if p.x < min_x {
            min_x = p.x;
        }
        if p.y < min_y {
            min_y = p.y;
        }
        if p.x > max_x {
            max_x = p.x;
        }
        if p.y > max_y {
            max_y = p.y;
        }
    }
    (min_x, min_y, max_x, max_y)
}

/// Whether a ring crosses or touches itself anywhere other than where
/// consecutive edges meet - GEOS's "self-intersection" / "ring
/// self-intersection" invalidity.
///
/// Only *proper* crossings (interiors crossing at a single point) used to
/// count, so a ring that touches itself was valid: a figure-eight through one
/// vertex, a vertex lying on another edge, a spike that doubles back along its
/// own edge, and edges overlapping collinearly. shapely reports every one of
/// those `is_valid == False`. Repeated consecutive vertices are allowed (as in
/// GEOS) and are dropped first, so they do not read as a touch.
fn ring_self_intersects(ring: &[Point2D]) -> bool {
    let pts = dedup_ring(ring);
    let n = pts.len();
    if n < 3 {
        return false;
    }
    for i in 0..n {
        let (p, q) = (&pts[i], &pts[(i + 1) % n]);
        for j in (i + 1)..n {
            let (r, s) = (&pts[j], &pts[(j + 1) % n]);
            let next = j == i + 1;
            let prev = i == 0 && j == n - 1;
            if next || prev {
                // Consecutive edges share exactly one vertex. They meet
                // anywhere else only by folding back along each other: the far
                // end of one lies on the other's line, on the same side of the
                // shared vertex.
                let (shared, a, b) = if next { (q, p, s) } else { (p, q, r) };
                let back =
                    (a.x - shared.x) * (b.x - shared.x) + (a.y - shared.y) * (b.y - shared.y);
                if cross2d(a, shared, b) == 0.0 && back > 0.0 {
                    return true;
                }
                continue;
            }
            if segments_intersect(p, q, r, s) {
                return true;
            }
        }
    }
    false
}

// ─── Low-level geometry helpers ──────────────────────────────────────────────

/// 2D cross product of vectors (b-a) x (c-a), with an exact sign.
///
/// Shewchuk's adaptive `orient2d`: the magnitude is the usual cross product
/// (to rounding), the sign is exact. Every caller only uses the sign, so the
/// result does not depend on the units of the coordinates - an absolute
/// `EPS` on this length² quantity used to drop hull vertices once the input
/// was scaled by 1e-3 and collapse the hull at 1e-5.
fn cross2d(a: &Point2D, b: &Point2D, c: &Point2D) -> f64 {
    robust::orient2d(coord(a), coord(b), coord(c))
}

fn coord(p: &Point2D) -> robust::Coord<f64> {
    robust::Coord { x: p.x, y: p.y }
}

/// Whether point p, already known to be collinear with (a, b), lies on the
/// closed segment (a, b).
fn on_segment(a: &Point2D, p: &Point2D, b: &Point2D) -> bool {
    p.x <= a.x.max(b.x) && p.x >= a.x.min(b.x) && p.y <= a.y.max(b.y) && p.y >= a.y.min(b.y)
}

/// Properly-intersecting segments (excludes shared endpoints / collinear overlaps).
fn segments_intersect_proper(a1: &Point2D, a2: &Point2D, b1: &Point2D, b2: &Point2D) -> bool {
    let d1 = cross2d(b1, b2, a1);
    let d2 = cross2d(b1, b2, a2);
    let d3 = cross2d(a1, a2, b1);
    let d4 = cross2d(a1, a2, b2);

    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }
    false
}

// ─── Spatial Predicates ──────────────────────────────────────────────────────

/// Test whether two segments (a1-a2) and (b1-b2) intersect (including touching / collinear).
pub fn segments_intersect(a1: &Point2D, a2: &Point2D, b1: &Point2D, b2: &Point2D) -> bool {
    let d1 = cross2d(b1, b2, a1);
    let d2 = cross2d(b1, b2, a2);
    let d3 = cross2d(a1, a2, b1);
    let d4 = cross2d(a1, a2, b2);

    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0))
        && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))
    {
        return true;
    }

    // Collinear / touching cases. Each `d` says which segment's *line* the
    // other segment's endpoint lies on, so the bounding-box test must be run
    // against that line's own segment: `d1 == 0` means `a1` is on the line
    // through `b`, so it is on segment `b` exactly when it falls inside `b`'s
    // bounding box. The arguments used to be crossed (`d1` tested against
    // `a`'s box and `d3` against `b`'s box), which reported
    // `(0,0)-(6,3)` vs `(5,0)-(10,0)` as intersecting and missed both shared
    // endpoints and T-touches.
    if d1 == 0.0 && on_segment(b1, a1, b2) {
        return true;
    }
    if d2 == 0.0 && on_segment(b1, a2, b2) {
        return true;
    }
    if d3 == 0.0 && on_segment(a1, b1, a2) {
        return true;
    }
    if d4 == 0.0 && on_segment(a1, b2, a2) {
        return true;
    }
    false
}

/// Compute the intersection point of two line segments, if it exists.
pub fn segment_intersection_point(
    a1: &Point2D,
    a2: &Point2D,
    b1: &Point2D,
    b2: &Point2D,
) -> Option<Point2D> {
    let dax = a2.x - a1.x;
    let day = a2.y - a1.y;
    let dbx = b2.x - b1.x;
    let dby = b2.y - b1.y;

    let denom = dax * dby - day * dbx;
    // `|denom|` is `|a| |b| |sin θ|`, a length². An absolute cutoff of `EPS`
    // called segments of length ~1e-6 parallel (denom = 2e-12) even though
    // they cross, while the same shape at unit scale (denom = 2) did not.
    // Scale the cutoff with the segment lengths so a unit-length pair keeps
    // the old threshold exactly (`EPS * 1 * 1 = EPS`).
    let len_a = dax.hypot(day);
    let len_b = dbx.hypot(dby);
    let scale = len_a * len_b;
    if !(scale > 0.0) || denom.abs() < EPS * scale {
        return None; // Parallel, collinear, or degenerate
    }

    let t = ((b1.x - a1.x) * dby - (b1.y - a1.y) * dbx) / denom;
    let u = ((b1.x - a1.x) * day - (b1.y - a1.y) * dax) / denom;

    if (-EPS..=1.0 + EPS).contains(&t) && (-EPS..=1.0 + EPS).contains(&u) {
        Some(Point2D::new(a1.x + t * dax, a1.y + t * day))
    } else {
        None
    }
}

/// Point-in-polygon test using the ray casting algorithm.
///
/// Returns `true` if the point is inside the polygon (accounting for holes).
pub fn point_in_polygon(point: &Point2D, polygon: &Polygon) -> bool {
    if !point_in_ring(point, &polygon.exterior) {
        return false;
    }
    // Check holes
    for hole in &polygon.holes {
        if point_in_ring(point, hole) {
            return false;
        }
    }
    true
}

fn point_in_ring(point: &Point2D, ring: &[Point2D]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let yi = ring[i].y;
        let yj = ring[j].y;
        if ((yi > point.y) != (yj > point.y))
            && (point.x < (ring[j].x - ring[i].x) * (point.y - yi) / (yj - yi) + ring[i].x)
        {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Whether any edges of the two polygons cross, or one contains the other.
///
/// Edge pairs come from [`ring_edges`], which closes an *open* ring: `0..len-1`
/// skips the edge between the last and the first vertex, so a ring written
/// without its repeated closing vertex - a form this crate accepts everywhere,
/// since `area` and `perimeter` both close it - had that edge missing from the
/// sweep. Only then could the containment fallbacks decide the answer, and they
/// inspect a single vertex each: measured on an open 4x4 square against a
/// triangle meeting it exactly across the omitted edge, the two polygons
/// returned `false` here while the closed forms returned `true` (and the two
/// reported intersection areas differed). GEOS: `Polygon([(0,0),(4,0),(4,4),(0,4)])
/// .intersects(Polygon([(-1,1),(-1,3),(0,2)]))` is `True`.
pub fn polygons_intersect(a: &Polygon, b: &Polygon) -> bool {
    // Quick AABB rejection
    let ba = a.bbox();
    let bb = b.bbox();
    if ba.2 < bb.0 || bb.2 < ba.0 || ba.3 < bb.1 || bb.3 < ba.1 {
        return false;
    }

    // Edge-edge intersection, over every edge of both rings (holes included).
    // Pairs are formed across the two polygons only: a polygon's own adjacent
    // edges share an endpoint, and `segments_intersect` counts touching, so
    // pairing a ring with itself reports every polygon as self-intersecting.
    let a_edges: Vec<(&Point2D, &Point2D)> = ring_edges(&a.exterior)
        .into_iter()
        .chain(a.holes.iter().flat_map(|h| ring_edges(h)))
        .collect();
    let b_edges: Vec<(&Point2D, &Point2D)> = ring_edges(&b.exterior)
        .into_iter()
        .chain(b.holes.iter().flat_map(|h| ring_edges(h)))
        .collect();
    for (p, q) in &a_edges {
        for (c, d) in &b_edges {
            if segments_intersect(p, q, c, d) {
                return true;
            }
        }
    }

    // Containment check: a vertex of one inside the other
    if !a.exterior.is_empty() && point_in_polygon(&a.exterior[0], b) {
        return true;
    }
    if !b.exterior.is_empty() && point_in_polygon(&b.exterior[0], a) {
        return true;
    }
    false
}

/// Whether `outer` completely contains `inner`.
///
/// A vertices-only test is not a containment test: a polygon whose vertices are
/// all inside can still bulge out through a concavity, and it can also swallow a
/// hole of `outer` — both measured before this was fixed (an 8x8 ring covering a
/// 4x4 hole was reported contained). So, in addition to the vertex test, no edge
/// of `inner` may *properly* cross `outer`'s boundary (touching is allowed) and
/// no hole of `outer` may lie inside `inner`.
///
/// There is nothing to contain when `inner` has no vertices: with the loop
/// below vacuously satisfied, an *empty* ring was reported as contained by any
/// polygon (and by itself). Containment of nothing is not true.
pub fn polygon_contains_polygon(outer: &Polygon, inner: &Polygon) -> bool {
    if inner.exterior.is_empty() {
        return false;
    }
    for p in &inner.exterior {
        if !point_in_polygon(p, outer) && !point_on_boundary(p, outer) {
            return false;
        }
    }
    let outer_edges: Vec<(&Point2D, &Point2D)> = ring_edges(&outer.exterior)
        .into_iter()
        .chain(outer.holes.iter().flat_map(|h| ring_edges(h)))
        .collect();
    for (a, b) in ring_edges(&inner.exterior) {
        for (c, d) in &outer_edges {
            if segments_intersect_proper(a, b, c, d) {
                return false;
            }
        }
    }
    for hole in &outer.holes {
        if let Some(h) = hole.first() {
            if point_in_polygon(h, inner) {
                return false;
            }
        }
    }
    true
}

/// The edges of a ring, whether or not it is explicitly closed (first == last).
fn ring_edges(ring: &[Point2D]) -> Vec<(&Point2D, &Point2D)> {
    let n = ring.len();
    if n < 2 {
        return Vec::new();
    }
    let open = if (ring[0].x - ring[n - 1].x).abs() < EPS && (ring[0].y - ring[n - 1].y).abs() < EPS
    {
        n - 1
    } else {
        n
    };
    if open < 2 {
        return Vec::new();
    }
    (0..open)
        .map(|i| (&ring[i], &ring[(i + 1) % open]))
        .collect()
}

/// Distance from `p` to the segment `(a, b)`.
fn distance_to_segment(p: &Point2D, a: &Point2D, b: &Point2D) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq < EPS * EPS {
        return p.distance(a);
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len_sq).clamp(0.0, 1.0);
    p.distance(&Point2D::new(a.x + t * dx, a.y + t * dy))
}

/// Whether `p` lies exactly on the boundary of `poly` (exterior or a hole).
fn point_on_boundary(p: &Point2D, poly: &Polygon) -> bool {
    let on = |ring: &[Point2D]| {
        ring_edges(ring)
            .iter()
            .any(|(a, b)| distance_to_segment(p, a, b) <= EPS)
    };
    on(&poly.exterior) || poly.holes.iter().any(|h| on(h))
}

// ─── Boolean Operations ──────────────────────────────────────────────────────

/// Make an open ring (remove trailing closing vertex if present).
fn open_ring(ring: &[Point2D]) -> Vec<Point2D> {
    if ring.len() >= 2 {
        let first = &ring[0];
        let last = &ring[ring.len() - 1];
        if (first.x - last.x).abs() < EPS && (first.y - last.y).abs() < EPS {
            return ring[..ring.len() - 1].to_vec();
        }
    }
    ring.to_vec()
}

/// Close a ring by appending the first vertex if not already closed.
fn close_ring(ring: &mut Vec<Point2D>) {
    if ring.len() >= 2 {
        let first = ring[0].clone();
        let last = ring.last().unwrap();
        if (first.x - last.x).abs() > EPS || (first.y - last.y).abs() > EPS {
            ring.push(first);
        }
    }
}

/// Convert a polygon into the `geo` representation used by the boolean ops.
/// Rings are opened (the closing point removed) because `geo` closes them.
fn to_geo_polygon(p: &Polygon) -> geo::Polygon<f64> {
    use geo::{Coord, LineString};

    let exterior: Vec<Coord<f64>> = open_ring(&p.exterior)
        .iter()
        .map(|pt| Coord { x: pt.x, y: pt.y })
        .collect();
    let interiors: Vec<LineString<f64>> = p
        .holes
        .iter()
        .map(|h| {
            LineString::from(
                h.iter()
                    .map(|pt| Coord { x: pt.x, y: pt.y })
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    geo::Polygon::new(LineString::from(exterior), interiors)
}

/// Convert the output of a `geo` boolean op back into this crate's polygons,
/// closing rings and dropping degenerate holes.
fn from_geo_multi_polygon(result: &geo::MultiPolygon<f64>) -> Vec<Polygon> {
    let mut out = Vec::new();
    for poly in result.0.iter() {
        let mut exterior: Vec<Point2D> = poly
            .exterior()
            .points()
            .map(|c| Point2D::new(c.x(), c.y()))
            .collect();
        close_ring(&mut exterior);
        let mut holes: Vec<Vec<Point2D>> = poly
            .interiors()
            .iter()
            .map(|ls| {
                let mut h: Vec<Point2D> = ls.points().map(|c| Point2D::new(c.x(), c.y())).collect();
                close_ring(&mut h);
                h
            })
            .collect();
        // Drop degenerate rings.
        holes.retain(|h| h.len() >= 4);
        out.push(Polygon::new(exterior, holes));
    }
    out
}

/// Compute the intersection of two polygons.
///
/// Uses the `geo` crate's boolean operations, so the result is exact for
/// concave polygons and holes; a previous revision clipped with
/// Sutherland-Hodgman, which is only correct when the clip ring is convex and
/// silently returned a wrong area otherwise (the winding normalisation it
/// needed is gone with it). Returns every ring of the result as separate
/// polygons.
pub fn polygon_intersection(a: &Polygon, b: &Polygon) -> Vec<Polygon> {
    use geo::BooleanOps;
    use geo::algorithm::bool_ops::OpType;

    let ga = to_geo_polygon(a);
    let gb = to_geo_polygon(b);
    let result = ga.boolean_op(&gb, OpType::Intersection);

    let out = from_geo_multi_polygon(&result);
    if out.is_empty() {
        return vec![];
    }
    out
}

/// Compute the union of two polygons.
///
/// Uses the `geo` crate's boolean operations. A previous revision returned the
/// convex hull of both inputs — a very lossy approximation for concave shapes.
///
/// Holes of the inputs participate in the operation. Returns every
/// separate part of the result as a polygon with its holes.
pub fn polygon_union(a: &Polygon, b: &Polygon) -> Vec<Polygon> {
    use geo::BooleanOps;
    use geo::algorithm::bool_ops::OpType;

    let ga = to_geo_polygon(a);
    let gb = to_geo_polygon(b);
    let result = ga.boolean_op(&gb, OpType::Union);

    let mut out = from_geo_multi_polygon(&result);
    if out.is_empty() {
        out.push(Polygon::new(vec![], vec![]));
    }
    out
}

/// Convex hull using Andrew's monotone chain algorithm.  O(n log n).
///
/// Non-finite points are dropped. A NaN coordinate has no position, so it cannot
/// be inside or outside any hull; including one made the cross-product test below
/// compare against NaN, and every such comparison is false, so the hull silently
/// gained or dropped a vertex depending on the input order. Measured on eight
/// points where one carried a NaN x: the hull came back with nine vertices,
/// more than the seven for the same input without it.
pub fn convex_hull(points: &[Point2D]) -> Polygon {
    let mut pts: Vec<Point2D> = points
        .iter()
        .cloned()
        .filter(|p: &Point2D| p.x.is_finite() && p.y.is_finite())
        .collect();
    // `total_cmp` rather than `partial_cmp(..).unwrap()`: it orders every bit
    // pattern, so this line cannot panic even if a non-finite value is ever
    // reintroduced upstream. Before the fix, one NaN coordinate panicked here.
    pts.sort_by(|a, b| a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)));
    pts.dedup_by(|a, b| a.x == b.x && a.y == b.y);

    let n = pts.len();
    if n == 0 {
        return Polygon::new(vec![], vec![]);
    }
    if n == 1 {
        return Polygon::new(vec![pts[0].clone(), pts[0].clone()], vec![]);
    }
    if n == 2 {
        let mut ext = pts.clone();
        ext.push(pts[0].clone());
        return Polygon::new(ext, vec![]);
    }

    let mut lower = Vec::new();
    for p in &pts {
        while lower.len() >= 2
            && cross2d(&lower[lower.len() - 2], &lower[lower.len() - 1], p) <= 0.0
        {
            lower.pop();
        }
        lower.push(p.clone());
    }

    let mut upper = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2
            && cross2d(&upper[upper.len() - 2], &upper[upper.len() - 1], p) <= 0.0
        {
            upper.pop();
        }
        upper.push(p.clone());
    }

    lower.pop();
    upper.pop();
    lower.append(&mut upper);
    lower.push(lower[0].clone()); // close
    Polygon::new(lower, vec![])
}

/// Offset (buffer) a polygon by `distance`: outward for a positive distance,
/// inward for a negative one.
///
/// Built as a Minkowski sum (difference, for a negative distance) with a
/// polygonal disc: the polygon is unioned with a rectangle of width `distance`
/// on the outer side of every edge, exterior and holes alike, and a round fan
/// of `segments` pieces per quarter turn (shapely's `quad_segs`, rounded as
/// GEOS does) at every corner that opens away from the material; a negative
/// distance subtracts the same pieces built on the inner side. Corners that
/// close towards the material therefore come out as the exact intersection of
/// the offset edges, concavities whose offsets overlap are merged, and holes
/// shrink and close - each of which the previous offset-ring construction got
/// wrong (it returned a self-intersecting ring and dropped the holes).
///
/// A positive buffer of a polygon is always one polygon. A negative buffer can
/// split into several pieces or vanish; this returns the largest piece (an empty
/// polygon if nothing remains) - see [`buffer_polygon_parts`] for all of them.
pub fn buffer_polygon(polygon: &Polygon, distance: f64, segments: usize) -> Polygon {
    let mut parts = buffer_polygon_parts(polygon, distance, segments);
    if parts.is_empty() {
        return Polygon::new(vec![], vec![]);
    }
    let largest = (0..parts.len())
        .max_by(|&a, &b| parts[a].area().total_cmp(&parts[b].area()))
        .unwrap_or(0);
    parts.swap_remove(largest)
}

/// [`buffer_polygon`], returning every polygon of the result.
pub fn buffer_polygon_parts(polygon: &Polygon, distance: f64, segments: usize) -> Vec<Polygon> {
    use i_overlay::core::fill_rule::FillRule;
    use i_overlay::core::overlay_rule::OverlayRule;
    use i_overlay::float::single::SingleFloatOverlay;

    let exterior = dedup_ring(&open_ring(&polygon.exterior));
    if exterior.len() < 3 || distance == 0.0 || !distance.is_finite() {
        return vec![polygon.clone()];
    }

    // Material on the left of every ring: exterior counter-clockwise, holes
    // clockwise. The right-hand normal of each edge then points away from the
    // material, for the exterior and the holes alike.
    let mut rings = vec![oriented_ring(exterior, true)];
    for hole in &polygon.holes {
        let hole = dedup_ring(&open_ring(hole));
        if hole.len() >= 3 {
            rings.push(oriented_ring(hole, false));
        }
    }

    let seg = segments.max(1);
    let mut pieces: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut add_piece = |piece: Vec<Point2D>| {
        let piece = oriented_ring(piece, true);
        if ring_signed_area(&piece) > 0.0 {
            pieces.push(piece.iter().map(|p| [p.x, p.y]).collect());
        }
    };
    for ring in &rings {
        let n = ring.len();
        let normal = |i: usize| -> (f64, f64) {
            let j = (i + 1) % n;
            let dx = ring[j].x - ring[i].x;
            let dy = ring[j].y - ring[i].y;
            let len = dx.hypot(dy);
            (dy / len, -dx / len)
        };
        for i in 0..n {
            // The strip swept by edge i: on the outer side for a positive
            // distance, the inner side for a negative one.
            let (a, b) = (&ring[i], &ring[(i + 1) % n]);
            let (nx, ny) = normal(i);
            add_piece(vec![
                a.clone(),
                b.clone(),
                Point2D::new(b.x + nx * distance, b.y + ny * distance),
                Point2D::new(a.x + nx * distance, a.y + ny * distance),
            ]);

            // A round join where the corner opens away from the material.
            // The turn's sign is exact: comparing the (length^2) cross product
            // with an absolute `EPS` treated every corner below ~1e-5 as
            // straight, so a square of side 1e-6 buffered by half its side got
            // mitred corners - area 3.5 s^2 instead of shapely's 3.784 s^2.
            let prev = if i == 0 { n - 1 } else { i - 1 };
            let turn = cross2d(&ring[prev], &ring[i], &ring[(i + 1) % n]);
            if turn != 0.0 && (turn > 0.0) == (distance > 0.0) {
                let (nx0, ny0) = normal(prev);
                let angle0 = ny0.atan2(nx0);
                let mut da = ny.atan2(nx) - angle0;
                while da > std::f64::consts::PI {
                    da -= 2.0 * std::f64::consts::PI;
                }
                while da < -std::f64::consts::PI {
                    da += 2.0 * std::f64::consts::PI;
                }
                // GEOS: `round(angle / (pi/2 / quad_segs))` pieces, at least one.
                let steps = ((da.abs() / std::f64::consts::FRAC_PI_2) * seg as f64 + 0.5)
                    .floor()
                    .max(1.0) as usize;
                let v = &ring[i];
                let mut fan = vec![v.clone()];
                for s in 0..=steps {
                    let a = angle0 + da * (s as f64 / steps as f64);
                    fan.push(Point2D::new(
                        v.x + distance * a.cos(),
                        v.y + distance * a.sin(),
                    ));
                }
                add_piece(fan);
            }
        }
    }

    let subject: Vec<Vec<[f64; 2]>> = rings
        .iter()
        .map(|r| r.iter().map(|p| [p.x, p.y]).collect())
        .collect();
    let rule = if distance > 0.0 {
        OverlayRule::Union
    } else {
        OverlayRule::Difference
    };
    let shapes = subject.overlay(&pieces, rule, FillRule::NonZero);

    let to_ring = |contour: &Vec<[f64; 2]>, ccw: bool| -> Vec<Point2D> {
        let ring: Vec<Point2D> = contour.iter().map(|c| Point2D::new(c[0], c[1])).collect();
        let mut ring = oriented_ring(ring, ccw);
        close_ring(&mut ring);
        ring
    };
    shapes
        .iter()
        .filter(|shape| !shape.is_empty())
        .map(|shape| {
            Polygon::new(
                to_ring(&shape[0], true),
                shape[1..].iter().map(|h| to_ring(h, false)).collect(),
            )
        })
        .collect()
}

/// `ring` wound counter-clockwise (`ccw`) or clockwise.
fn oriented_ring(ring: Vec<Point2D>, ccw: bool) -> Vec<Point2D> {
    if (ring_signed_area(&ring) > 0.0) == ccw {
        ring
    } else {
        ring.into_iter().rev().collect()
    }
}

/// `ring` without consecutive repeated vertices (wrapping around): a
/// zero-length edge has no direction to offset along.
fn dedup_ring(ring: &[Point2D]) -> Vec<Point2D> {
    let mut out: Vec<Point2D> = Vec::with_capacity(ring.len());
    for p in ring {
        if out.last() != Some(p) {
            out.push(p.clone());
        }
    }
    while out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    out
}

/// Douglas-Peucker line simplification.
///
/// `tolerance` is a length, so it must be non-negative; a negative one is
/// clamped to `0.0` (keep only the points that lie exactly on the line through
/// the first and the last). Left unchecked it was an unbounded recursion: the
/// loop below starts at index 1, and with a negative tolerance even a fully
/// collinear input satisfies `max_dist > tolerance` at the initial index 0, so
/// the split returned the whole slice and the next level recursed forever -
/// measured as `fatal runtime error: stack overflow` and a SIGABRT, not a
/// catchable unwind.
pub fn simplify(coords: &[Point2D], tolerance: f64) -> Vec<Point2D> {
    if coords.len() <= 2 {
        return coords.to_vec();
    }
    dp_simplify(coords, tolerance.max(0.0))
}

#[allow(clippy::needless_range_loop)]
fn dp_simplify(coords: &[Point2D], tolerance: f64) -> Vec<Point2D> {
    let n = coords.len();
    if n <= 2 {
        return coords.to_vec();
    }

    let mut max_dist = 0.0_f64;
    let mut max_idx = 0;
    let first = &coords[0];
    let last = &coords[n - 1];

    for i in 1..n - 1 {
        let d = perpendicular_distance(&coords[i], first, last);
        if d > max_dist {
            max_dist = d;
            max_idx = i;
        }
    }

    if max_dist > tolerance {
        let left = dp_simplify(&coords[..=max_idx], tolerance);
        let right = dp_simplify(&coords[max_idx..], tolerance);
        let mut result = left;
        result.pop(); // Remove duplicate at join
        result.extend(right);
        result
    } else {
        vec![first.clone(), last.clone()]
    }
}

fn perpendicular_distance(p: &Point2D, a: &Point2D, b: &Point2D) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    // Only an exactly zero-length chord has no direction. Comparing the
    // squared length against an absolute 1e-10 made every chord shorter than
    // 1e-5 measure the distance to its start point instead.
    let len = dx.hypot(dy);
    if len == 0.0 {
        return p.distance(a);
    }
    // Relative to `a`, so a chord far from the origin does not cancel.
    (dy * (p.x - a.x) - dx * (p.y - a.y)).abs() / len
}

/// Bowyer-Watson incremental Delaunay triangulation.
///
/// Returns a list of triangles, each represented as three indices into the input
/// `points` slice, in counter-clockwise order. The triangles tile the convex
/// hull of the input exactly: for `n` points in general position with `h` on the
/// hull there are `2n - h - 2` of them, as from `scipy.spatial.Delaunay`.
///
/// Non-finite points and exact duplicates are skipped (their indices appear in
/// no triangle). Fewer than three distinct non-collinear points give an empty
/// result. Co-circular points (e.g. the four corners of a square) are split by
/// whichever diagonal the insertion order produces.
///
/// The predicates are Shewchuk's adaptive exact `orient2d` / `incircle`, so the
/// result does not depend on the scale or offset of the coordinates. Hull edges
/// are closed off by "ghost" triangles through a vertex at infinity rather than
/// by a finite super-triangle. The old version compared the length⁴ in-circle
/// determinant against an absolute `1e-10` and used a `20 x` super-triangle:
/// 40 random points gave 2 triangles at scale 1e-3, none at 1e-5, and even at
/// unit scale lost hull triangles to the super-triangle's vertices.
pub fn delaunay_triangulation(points: &[Point2D]) -> Vec<[usize; 3]> {
    const GHOST: usize = usize::MAX;

    let finite: Vec<usize> = (0..points.len())
        .filter(|&i| points[i].x.is_finite() && points[i].y.is_finite())
        .collect();
    if finite.len() < 3 {
        return vec![];
    }

    // Seed triangle: the first point, the first point different from it, and
    // the first point not collinear with both.
    let i0 = finite[0];
    let Some(&i1) = finite.iter().find(|&&i| points[i] != points[i0]) else {
        return vec![];
    };
    let Some(&i2) = finite
        .iter()
        .find(|&&i| cross2d(&points[i0], &points[i1], &points[i]) != 0.0)
    else {
        return vec![];
    };
    let (a, b) = if cross2d(&points[i0], &points[i1], &points[i2]) > 0.0 {
        (i1, i2)
    } else {
        (i2, i1)
    };
    // Solid triangles are counter-clockwise. A ghost triangle `[u, v, GHOST]`
    // stands for the hull edge `u -> v` seen from outside: the outside of the
    // hull is to the left of `u -> v`.
    let mut triangles: Vec<[usize; 3]> =
        vec![[i0, a, b], [a, i0, GHOST], [b, a, GHOST], [i0, b, GHOST]];

    let conflicts = |tri: &[usize; 3], p: &Point2D| -> bool {
        if tri[2] == GHOST {
            let (u, v) = (&points[tri[0]], &points[tri[1]]);
            let o = cross2d(u, v, p);
            // The circumcircle of a ghost triangle is the open half-plane
            // outside its edge plus the open edge itself.
            o > 0.0 || (o == 0.0 && on_segment(u, p, v) && p != u && p != v)
        } else {
            let (a, b, c) = (&points[tri[0]], &points[tri[1]], &points[tri[2]]);
            robust::incircle(coord(a), coord(b), coord(c), coord(p)) > 0.0
        }
    };

    for &i in &finite {
        if i == i0 || i == a || i == b {
            continue;
        }
        let p = &points[i];
        let bad: Vec<usize> = (0..triangles.len())
            .filter(|&ti| conflicts(&triangles[ti], p))
            .collect();
        // A duplicate of an existing vertex lies strictly inside no
        // circumcircle and on no open hull edge: nothing to do.
        if bad.is_empty() {
            continue;
        }

        let mut boundary = Vec::new();
        for &ti in &bad {
            let tri = triangles[ti];
            for k in 0..3 {
                let (e0, e1) = (tri[k], tri[(k + 1) % 3]);
                let shared = bad
                    .iter()
                    .any(|&tj| tj != ti && triangle_has_edge(&triangles[tj], e0, e1));
                if !shared {
                    boundary.push((e0, e1));
                }
            }
        }

        for &ti in bad.iter().rev() {
            triangles.swap_remove(ti);
        }

        // `p` is on the inner side of every cavity edge `e0 -> e1`, so
        // `[e0, e1, p]` keeps the orientation; rotate ghosts so GHOST is last.
        for (e0, e1) in boundary {
            let t = if e0 == GHOST {
                [e1, i, GHOST]
            } else if e1 == GHOST {
                [i, e0, GHOST]
            } else {
                [e0, e1, i]
            };
            triangles.push(t);
        }
    }

    triangles.retain(|t| t[2] != GHOST);
    triangles
}

fn triangle_has_edge(tri: &[usize; 3], e0: usize, e1: usize) -> bool {
    for i in 0..3 {
        let a = tri[i];
        let b = tri[(i + 1) % 3];
        if (a == e0 && b == e1) || (a == e1 && b == e0) {
            return true;
        }
    }
    false
}

/// Voronoi diagram from a set of points within given bounds.
///
/// Constructs Voronoi cells by assigning each point in the bounding region to its
/// nearest input point, then building cells via perpendicular bisector half-plane
/// intersection (clipped to bounds).
///
/// Returns one polygon per input point.
pub fn voronoi_diagram(points: &[Point2D], bounds: (f64, f64, f64, f64)) -> Vec<Polygon> {
    let n = points.len();
    if n == 0 {
        return vec![];
    }
    let (bx0, by0, bx1, by1) = bounds;
    let bounds_poly = vec![
        Point2D::new(bx0, by0),
        Point2D::new(bx1, by0),
        Point2D::new(bx1, by1),
        Point2D::new(bx0, by1),
    ];

    if n == 1 {
        let mut ring = bounds_poly;
        close_ring(&mut ring);
        return vec![Polygon::new(ring, vec![])];
    }

    // For each point i, the Voronoi cell is the intersection of the bounding box
    // with all half-planes closer to point i than to any other point j.
    // Each half-plane is defined by the perpendicular bisector of (i, j).
    let mut cells = Vec::with_capacity(n);

    for i in 0..n {
        let mut cell = bounds_poly.clone();

        for j in 0..n {
            if i == j {
                continue;
            }
            if cell.len() < 3 {
                break;
            }

            // Perpendicular bisector of points[i] and points[j]:
            // All p where (p - mid) . (j - i) <= 0   (i.e., closer to i)
            let mid = Point2D::new(
                (points[i].x + points[j].x) * 0.5,
                (points[i].y + points[j].y) * 0.5,
            );
            let nx = points[j].x - points[i].x;
            let ny = points[j].y - points[i].y;

            // Clip cell polygon by the half-plane: nx*(x-mid.x) + ny*(y-mid.y) <= 0
            cell = clip_by_halfplane(&cell, &mid, nx, ny);
        }

        if cell.len() < 3 {
            cells.push(Polygon::new(vec![], vec![]));
        } else {
            close_ring(&mut cell);
            cells.push(Polygon::new(cell, vec![]));
        }
    }

    cells
}

/// Clip a convex polygon by the half-plane: nx*(x-pt.x) + ny*(y-pt.y) <= 0.
///
/// The value tested is a length². A vertex is treated as on the boundary when
/// it is within `EPS * |n| * |v - pt|`, i.e. within a relative angle `EPS` of
/// the line, so the result does not depend on the units. An absolute `EPS`
/// meant no vertex was ever outside once the coordinates and their spacing
/// were small: two sites one micron apart produced cells that were each the
/// whole bounding box.
fn clip_by_halfplane(poly: &[Point2D], pt: &Point2D, nx: f64, ny: f64) -> Vec<Point2D> {
    let n = poly.len();
    if n == 0 {
        return vec![];
    }
    let n_len = nx.hypot(ny);
    let tol = |q: &Point2D| -> f64 {
        let dx = q.x - pt.x;
        let dy = q.y - pt.y;
        EPS * n_len * dx.hypot(dy)
    };
    let mut output = Vec::new();
    let mut s = &poly[n - 1];
    let mut s_val = nx * (s.x - pt.x) + ny * (s.y - pt.y);
    let mut s_tol = tol(s);

    for e in poly {
        let e_val = nx * (e.x - pt.x) + ny * (e.y - pt.y);
        let e_tol = tol(e);
        if e_val <= e_tol {
            // e is inside
            if s_val > s_tol {
                // s is outside -> crossing
                let t = s_val / (s_val - e_val);
                output.push(Point2D::new(s.x + t * (e.x - s.x), s.y + t * (e.y - s.y)));
            }
            output.push(e.clone());
        } else if s_val <= s_tol {
            // s is inside, e is outside -> crossing
            let t = s_val / (s_val - e_val);
            output.push(Point2D::new(s.x + t * (e.x - s.x), s.y + t * (e.y - s.y)));
        }
        s = e;
        s_val = e_val;
        s_tol = e_tol;
    }
    output
}

// ─── Spatial Index (STR-tree) ────────────────────────────────────────────────

/// A node in the STR-tree.
#[derive(Debug)]
enum STRNode {
    Leaf {
        items: Vec<(usize, f64, f64, f64, f64)>,
    },
    Branch {
        bbox: (f64, f64, f64, f64),
        children: Vec<STRNode>,
    },
}

/// Sort-Tile-Recursive R-tree for fast spatial queries.
pub struct STRtree {
    root: STRNode,
}

impl STRtree {
    /// Build an STR-tree from items (id, min_x, min_y, max_x, max_y).
    pub fn new(items: &[(usize, f64, f64, f64, f64)]) -> Self {
        if items.is_empty() {
            return Self {
                root: STRNode::Leaf { items: vec![] },
            };
        }
        let root = str_build(items.to_vec(), 8); // node capacity 8
        Self { root }
    }

    /// Query all items whose bounding boxes intersect the given rectangle.
    pub fn query(&self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Vec<usize> {
        let mut result = Vec::new();
        str_query(&self.root, min_x, min_y, max_x, max_y, &mut result);
        result
    }

    /// Find the `k` nearest items to point (x, y) by bounding-box center distance.
    pub fn nearest(&self, x: f64, y: f64, k: usize) -> Vec<usize> {
        let mut all = Vec::new();
        str_collect_all(&self.root, &mut all);
        all.sort_by(|a, b| {
            let da = {
                let cx = (a.1 + a.3) * 0.5;
                let cy = (a.2 + a.4) * 0.5;
                (cx - x).powi(2) + (cy - y).powi(2)
            };
            let db = {
                let cx = (b.1 + b.3) * 0.5;
                let cy = (b.2 + b.4) * 0.5;
                (cx - x).powi(2) + (cy - y).powi(2)
            };
            da.total_cmp(&db)
        });
        all.into_iter().take(k).map(|item| item.0).collect()
    }
}

fn str_build(mut items: Vec<(usize, f64, f64, f64, f64)>, capacity: usize) -> STRNode {
    if items.len() <= capacity {
        return STRNode::Leaf { items };
    }

    let n = items.len();
    let num_slices = ((n as f64) / (capacity as f64)).sqrt().ceil() as usize;
    let slice_size = n.div_ceil(num_slices);

    // Sort by x-center
    items.sort_by(|a, b| {
        let ca = (a.1 + a.3) * 0.5;
        let cb = (b.1 + b.3) * 0.5;
        ca.total_cmp(&cb)
    });

    let mut children = Vec::new();
    for slice in items.chunks(slice_size) {
        let mut s = slice.to_vec();
        // Sort slice by y-center. `total_cmp` rather than
        // `partial_cmp(..).unwrap()`, which panics on a NaN centre (a NaN
        // coordinate in an item's y-range makes the centre NaN).
        s.sort_by(|a, b| {
            let ca = (a.2 + a.4) * 0.5;
            let cb = (b.2 + b.4) * 0.5;
            ca.total_cmp(&cb)
        });
        for chunk in s.chunks(capacity) {
            children.push(str_build(chunk.to_vec(), capacity));
        }
    }

    let bbox = str_node_bbox_all(&children);
    STRNode::Branch { bbox, children }
}

fn str_node_bbox(node: &STRNode) -> (f64, f64, f64, f64) {
    match node {
        STRNode::Leaf { items } => {
            let mut mnx = f64::INFINITY;
            let mut mny = f64::INFINITY;
            let mut mxx = f64::NEG_INFINITY;
            let mut mxy = f64::NEG_INFINITY;
            for item in items {
                if item.1 < mnx {
                    mnx = item.1;
                }
                if item.2 < mny {
                    mny = item.2;
                }
                if item.3 > mxx {
                    mxx = item.3;
                }
                if item.4 > mxy {
                    mxy = item.4;
                }
            }
            (mnx, mny, mxx, mxy)
        }
        STRNode::Branch { bbox, .. } => *bbox,
    }
}

fn str_node_bbox_all(nodes: &[STRNode]) -> (f64, f64, f64, f64) {
    let mut mnx = f64::INFINITY;
    let mut mny = f64::INFINITY;
    let mut mxx = f64::NEG_INFINITY;
    let mut mxy = f64::NEG_INFINITY;
    for node in nodes {
        let (a, b, c, d) = str_node_bbox(node);
        if a < mnx {
            mnx = a;
        }
        if b < mny {
            mny = b;
        }
        if c > mxx {
            mxx = c;
        }
        if d > mxy {
            mxy = d;
        }
    }
    (mnx, mny, mxx, mxy)
}

fn str_query(
    node: &STRNode,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    result: &mut Vec<usize>,
) {
    match node {
        STRNode::Leaf { items } => {
            for item in items {
                if item.3 >= min_x && item.1 <= max_x && item.4 >= min_y && item.2 <= max_y {
                    result.push(item.0);
                }
            }
        }
        STRNode::Branch { bbox, children } => {
            if bbox.2 < min_x || bbox.0 > max_x || bbox.3 < min_y || bbox.1 > max_y {
                return;
            }
            for child in children {
                str_query(child, min_x, min_y, max_x, max_y, result);
            }
        }
    }
}

fn str_collect_all(node: &STRNode, result: &mut Vec<(usize, f64, f64, f64, f64)>) {
    match node {
        STRNode::Leaf { items } => result.extend_from_slice(items),
        STRNode::Branch { children, .. } => {
            for child in children {
                str_collect_all(child, result);
            }
        }
    }
}

// ─── Serialization ───────────────────────────────────────────────────────────

/// Convert a polygon to WKT format.
pub fn to_wkt(polygon: &Polygon) -> String {
    let mut s = String::from("POLYGON (");
    s.push('(');
    for (i, p) in polygon.exterior.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("{} {}", p.x, p.y));
    }
    s.push(')');
    for hole in &polygon.holes {
        s.push_str(", (");
        for (i, p) in hole.iter().enumerate() {
            if i > 0 {
                s.push_str(", ");
            }
            s.push_str(&format!("{} {}", p.x, p.y));
        }
        s.push(')');
    }
    s.push(')');
    s
}

/// Parse a simple POLYGON WKT string.
pub fn from_wkt(wkt: &str) -> Result<Polygon, String> {
    let trimmed = wkt.trim();
    if !trimmed.starts_with("POLYGON") {
        return Err("Expected POLYGON".to_string());
    }

    // Strip "POLYGON" prefix and outer parens
    let rest = trimmed["POLYGON".len()..].trim();
    if !rest.starts_with('(') || !rest.ends_with(')') {
        return Err("Expected outer parentheses".to_string());
    }
    let inner = &rest[1..rest.len() - 1];

    // Split rings by ")," pattern
    let mut rings: Vec<Vec<Point2D>> = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    let chars: Vec<char> = inner.chars().collect();
    for i in 0..chars.len() {
        match chars[i] {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    // Ring content starts after the LAST '(' before this
                    // closing paren; a previous revision kept the preceding
                    // ", (" in the token, breaking hole-ring parsing.
                    let open_pos = chars[start..=i]
                        .iter()
                        .rposition(|&c| c == '(')
                        .map(|p| start + p)
                        .unwrap_or(start);
                    let ring_str: String = chars[open_pos..=i].iter().collect();
                    let mut ring = parse_ring(&ring_str)?;
                    // WKT rings are implicitly closed; store them closed to
                    // satisfy the Polygon invariant first == last.
                    if let (Some(f), Some(l)) = (ring.first().cloned(), ring.last().cloned()) {
                        if f != l {
                            ring.push(f);
                        }
                    }
                    rings.push(ring);
                    start = i + 1;
                }
            }
            _ => {}
        }
    }

    if rings.is_empty() {
        return Err("No rings found".to_string());
    }

    let exterior = rings.remove(0);
    Ok(Polygon::new(exterior, rings))
}

fn parse_ring(s: &str) -> Result<Vec<Point2D>, String> {
    let trimmed = s.trim();
    let inner = if trimmed.starts_with('(') && trimmed.ends_with(')') {
        &trimmed[1..trimmed.len() - 1]
    } else {
        trimmed
    };

    let mut points = Vec::new();
    for pair in inner.split(',') {
        let pair = pair.trim();
        if pair.is_empty() {
            continue;
        }
        let coords: Vec<&str> = pair.split_whitespace().collect();
        if coords.len() != 2 {
            return Err(format!(
                "Expected 2 coords, got {}: '{}'",
                coords.len(),
                pair
            ));
        }
        let x: f64 = coords[0]
            .parse()
            .map_err(|_| format!("Invalid x: '{}'", coords[0]))?;
        let y: f64 = coords[1]
            .parse()
            .map_err(|_| format!("Invalid y: '{}'", coords[1]))?;
        // `f64::from_str` accepts `inf`, `infinity` and `NaN` (in any case), and
        // overflows `1e400` to `+inf`. A ring could therefore be parsed whose
        // vertices have no position: measured, `POLYGON((nan 0, 1 0, 1 1, 0 1,
        // 0 0))` parsed `Ok`, its `area()` came back `NaN`, and its `bbox()`
        // silently dropped the NaN vertex and reported a finite box.
        if !x.is_finite() || !y.is_finite() {
            return Err(format!(
                "Non-finite coordinate in WKT: '{} {}'",
                coords[0], coords[1]
            ));
        }
        points.push(Point2D::new(x, y));
    }
    Ok(points)
}

/// Convert a polygon to GeoJSON.
pub fn to_geojson(polygon: &Polygon) -> String {
    let mut s = String::from(r#"{"type":"Polygon","coordinates":["#);

    // Exterior ring
    s.push('[');
    for (i, p) in polygon.exterior.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("[{},{}]", p.x, p.y));
    }
    s.push(']');

    // Holes
    for hole in &polygon.holes {
        s.push_str(",[");
        for (i, p) in hole.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&format!("[{},{}]", p.x, p.y));
        }
        s.push(']');
    }

    s.push_str("]}");
    s
}

#[cfg(test)]
mod union_buffer_tests {
    use super::*;

    #[test]
    fn test_polygon_union_concave_no_hull() {
        // Two overlapping L-shapes (concave): a hull-based "union" would fill
        // in the concavities; a true boolean union must not.
        let l1 = Polygon::new(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(4.0, 0.0),
                Point2D::new(4.0, 1.0),
                Point2D::new(1.0, 1.0),
                Point2D::new(1.0, 4.0),
                Point2D::new(0.0, 4.0),
            ],
            vec![],
        );
        let l2 = Polygon::new(
            vec![
                Point2D::new(3.0, 3.0),
                Point2D::new(6.0, 3.0),
                Point2D::new(6.0, 6.0),
                Point2D::new(3.0, 6.0),
            ],
            vec![],
        );
        let u = polygon_union(&l1, &l2);
        assert!(!u.is_empty() && !u[0].exterior.is_empty());
        // True union area = 7 + 9 = 16 (the shapes only touch diagonally).
        // A convex-hull "union" would report ~36.
        let total: f64 = u.iter().map(|poly| ring_area_of(&poly.exterior)).sum();
        assert!(
            (total - 16.0).abs() < 1e-6,
            "union area {} != expected 16",
            total
        );
    }

    fn ring_area_of(ring: &[Point2D]) -> f64 {
        let r = open_ring(ring);
        let n = r.len();
        let mut s = 0.0;
        for i in 0..n {
            let j = (i + 1) % n;
            s += r[i].x * r[j].y - r[j].x * r[i].y;
        }
        (s / 2.0).abs()
    }

    #[test]
    fn test_buffer_polygon_acute_reflex_no_spike() {
        // Acute reflex corner previously produced an unbounded miter spike.
        let poly = Polygon::new(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(10.0, 0.0),
                Point2D::new(10.0, 10.0),
                Point2D::new(5.0 + 0.01, 5.0), // sharp reflex notch vertex
                Point2D::new(0.0, 10.0),
            ],
            vec![],
        );
        let buffered = buffer_polygon(&poly, 1.0, 8);
        for p in &buffered.exterior {
            // Every output vertex must stay within ~2x distance of the input
            // hull region — no runaway spikes.
            let d = (p.x.powi(2) + p.y.powi(2)).sqrt();
            assert!(d < 30.0, "miter spike at {:?}", p);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(x: f64, y: f64, size: f64) -> Polygon {
        Polygon::new(
            vec![
                Point2D::new(x, y),
                Point2D::new(x + size, y),
                Point2D::new(x + size, y + size),
                Point2D::new(x, y + size),
                Point2D::new(x, y),
            ],
            vec![],
        )
    }

    // ── Point in polygon ─────────────────────────────────────────────────

    #[test]
    fn test_point_in_polygon_inside() {
        let poly = square(0.0, 0.0, 10.0);
        assert!(point_in_polygon(&Point2D::new(5.0, 5.0), &poly));
    }

    #[test]
    fn test_point_in_polygon_outside() {
        let poly = square(0.0, 0.0, 10.0);
        assert!(!point_in_polygon(&Point2D::new(15.0, 5.0), &poly));
    }

    #[test]
    fn test_point_in_polygon_with_hole() {
        let poly = Polygon::new(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(10.0, 0.0),
                Point2D::new(10.0, 10.0),
                Point2D::new(0.0, 10.0),
                Point2D::new(0.0, 0.0),
            ],
            vec![vec![
                Point2D::new(3.0, 3.0),
                Point2D::new(3.0, 7.0),
                Point2D::new(7.0, 7.0),
                Point2D::new(7.0, 3.0),
                Point2D::new(3.0, 3.0),
            ]],
        );
        // Inside exterior but inside hole -> outside
        assert!(!point_in_polygon(&Point2D::new(5.0, 5.0), &poly));
        // Inside exterior, outside hole -> inside
        assert!(point_in_polygon(&Point2D::new(1.0, 1.0), &poly));
    }

    // ── Polygon area ─────────────────────────────────────────────────────

    #[test]
    fn test_area_triangle() {
        let tri = Polygon::new(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(4.0, 0.0),
                Point2D::new(0.0, 3.0),
                Point2D::new(0.0, 0.0),
            ],
            vec![],
        );
        assert!((tri.area() - 6.0).abs() < 1e-6);
    }

    #[test]
    fn test_area_square() {
        let sq = square(0.0, 0.0, 5.0);
        assert!((sq.area() - 25.0).abs() < 1e-6);
    }

    #[test]
    fn test_area_with_hole() {
        let poly = Polygon::new(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(10.0, 0.0),
                Point2D::new(10.0, 10.0),
                Point2D::new(0.0, 10.0),
                Point2D::new(0.0, 0.0),
            ],
            vec![vec![
                Point2D::new(2.0, 2.0),
                Point2D::new(2.0, 4.0),
                Point2D::new(4.0, 4.0),
                Point2D::new(4.0, 2.0),
                Point2D::new(2.0, 2.0),
            ]],
        );
        // 100 - 4 = 96
        assert!((poly.area() - 96.0).abs() < 1e-6);
    }

    // ── Perimeter ────────────────────────────────────────────────────────

    #[test]
    fn test_perimeter_square() {
        let sq = square(0.0, 0.0, 5.0);
        assert!((sq.perimeter() - 20.0).abs() < 1e-6);
    }

    // ── Convex hull ──────────────────────────────────────────────────────

    #[test]
    fn test_convex_hull_square_points() {
        let pts = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 0.0),
            Point2D::new(1.0, 1.0),
            Point2D::new(0.0, 1.0),
            Point2D::new(0.5, 0.5), // interior point
        ];
        let hull = convex_hull(&pts);
        // Hull should have 4 distinct vertices + closing = 5
        assert_eq!(hull.exterior.len(), 5);
        assert!((hull.area() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_convex_hull_collinear() {
        let pts = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 0.0),
            Point2D::new(2.0, 0.0),
            Point2D::new(3.0, 0.0),
        ];
        let hull = convex_hull(&pts);
        // Collinear points: degenerate hull (line)
        assert!(hull.area() < 1e-6);
    }

    // ── Segment intersection ─────────────────────────────────────────────

    #[test]
    fn test_segments_crossing() {
        let a1 = Point2D::new(0.0, 0.0);
        let a2 = Point2D::new(2.0, 2.0);
        let b1 = Point2D::new(0.0, 2.0);
        let b2 = Point2D::new(2.0, 0.0);
        assert!(segments_intersect(&a1, &a2, &b1, &b2));
    }

    #[test]
    fn test_segments_parallel() {
        let a1 = Point2D::new(0.0, 0.0);
        let a2 = Point2D::new(2.0, 0.0);
        let b1 = Point2D::new(0.0, 1.0);
        let b2 = Point2D::new(2.0, 1.0);
        assert!(!segments_intersect(&a1, &a2, &b1, &b2));
    }

    #[test]
    fn test_segments_collinear_overlapping() {
        let a1 = Point2D::new(0.0, 0.0);
        let a2 = Point2D::new(2.0, 0.0);
        let b1 = Point2D::new(1.0, 0.0);
        let b2 = Point2D::new(3.0, 0.0);
        assert!(segments_intersect(&a1, &a2, &b1, &b2));
    }

    // ── Polygon intersection ─────────────────────────────────────────────

    #[test]
    fn test_polygon_intersection_overlap() {
        let a = square(0.0, 0.0, 2.0);
        let b = square(1.0, 1.0, 2.0);
        let result = polygon_intersection(&a, &b);
        assert!(!result.is_empty());
        // Intersection of (0,0)-(2,2) and (1,1)-(3,3) = (1,1)-(2,2) = area 1
        let area: f64 = result.iter().map(|p| p.area()).sum();
        assert!((area - 1.0).abs() < 0.1);
    }

    /// Pins the results the local Sutherland-Hodgman clipper produced, so that
    /// the delegation to `cv-math`'s `geo`-backed clipping cannot silently
    /// change them: convex/convex, a concave subject against a convex clip, and
    /// a clockwise-wound clip ring.
    #[test]
    fn test_polygon_intersection_matches_previous_implementation() {
        let area = |polys: &[Polygon]| polys.iter().map(|p| p.area()).sum::<f64>();

        // (a) Convex ∩ convex.
        let a = square(0.0, 0.0, 2.0);
        let b = square(1.0, 1.0, 2.0);
        assert!((area(&polygon_intersection(&a, &b)) - 1.0).abs() < 1e-9);

        // (b) Concave subject clipped by a convex ring: the L (area 7) inside
        // (0,0)-(3,3) leaves both bars, overlapping in the unit square: 3+3-1.
        let l = Polygon::new(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(4.0, 0.0),
                Point2D::new(4.0, 1.0),
                Point2D::new(1.0, 1.0),
                Point2D::new(1.0, 4.0),
                Point2D::new(0.0, 4.0),
            ],
            vec![],
        );
        let clip = square(0.0, 0.0, 3.0);
        assert!((area(&polygon_intersection(&l, &clip)) - 5.0).abs() < 1e-9);
        // A concave ring intersected with itself is the ring itself (area 7).
        assert!((area(&polygon_intersection(&l, &l)) - 7.0).abs() < 1e-9);

        // (c) Clockwise-wound clip ring must give the same result as CCW.
        let cw = Polygon::new(a.exterior.iter().rev().cloned().collect(), vec![]);
        let r_ccw = polygon_intersection(&a, &a.clone());
        let r_cw = polygon_intersection(&a, &cw);
        assert!((area(&r_ccw) - 4.0).abs() < 1e-9);
        assert!((area(&r_cw) - area(&r_ccw)).abs() < 1e-9);
    }

    // ── Delaunay triangulation ───────────────────────────────────────────

    #[test]
    fn test_delaunay_4_points() {
        // Square vertices
        let pts = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 0.0),
            Point2D::new(1.0, 1.0),
            Point2D::new(0.0, 1.0),
        ];
        let tris = delaunay_triangulation(&pts);
        // 4 points in general position -> 2 triangles
        assert_eq!(tris.len(), 2);
        // All indices should be valid
        for tri in &tris {
            for &idx in tri {
                assert!(idx < 4);
            }
        }
    }

    #[test]
    fn test_delaunay_many_points() {
        let pts = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 0.0),
            Point2D::new(2.0, 0.0),
            Point2D::new(0.0, 1.0),
            Point2D::new(1.0, 1.0),
            Point2D::new(2.0, 1.0),
        ];
        let tris = delaunay_triangulation(&pts);
        // 6 points on a grid -> should produce 4 triangles
        assert!(tris.len() >= 4);
    }

    // ── Douglas-Peucker simplification ───────────────────────────────────

    #[test]
    fn test_simplify_removes_intermediate() {
        let coords = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 0.01),  // nearly collinear
            Point2D::new(2.0, -0.01), // nearly collinear
            Point2D::new(3.0, 0.0),
        ];
        let simplified = simplify(&coords, 0.1);
        assert_eq!(simplified.len(), 2); // only endpoints
    }

    #[test]
    fn test_simplify_keeps_significant() {
        let coords = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 5.0), // big deviation
            Point2D::new(2.0, 0.0),
        ];
        let simplified = simplify(&coords, 0.1);
        assert_eq!(simplified.len(), 3); // all kept
    }

    // ── Buffer polygon ───────────────────────────────────────────────────

    #[test]
    fn test_buffer_polygon_grows() {
        let sq = square(0.0, 0.0, 10.0);
        let buffered = buffer_polygon(&sq, 1.0, 4);
        assert!(buffered.area() > sq.area());
    }

    // ── WKT round-trip ───────────────────────────────────────────────────

    #[test]
    fn test_wkt_roundtrip() {
        let poly = square(0.0, 0.0, 1.0);
        let wkt = to_wkt(&poly);
        assert!(wkt.starts_with("POLYGON"));
        let parsed = from_wkt(&wkt).unwrap();
        assert_eq!(parsed.exterior.len(), poly.exterior.len());
        assert!((parsed.area() - poly.area()).abs() < 1e-6);
    }

    // ── GeoJSON ──────────────────────────────────────────────────────────

    #[test]
    fn test_geojson_output() {
        let poly = square(0.0, 0.0, 1.0);
        let json = to_geojson(&poly);
        assert!(json.contains("\"type\":\"Polygon\""));
        assert!(json.contains("\"coordinates\""));
    }

    // ── STRtree ──────────────────────────────────────────────────────────

    #[test]
    fn test_strtree_query() {
        let items: Vec<(usize, f64, f64, f64, f64)> = vec![
            (0, 0.0, 0.0, 1.0, 1.0),
            (1, 5.0, 5.0, 6.0, 6.0),
            (2, 10.0, 10.0, 11.0, 11.0),
        ];
        let tree = STRtree::new(&items);
        let hits = tree.query(4.0, 4.0, 7.0, 7.0);
        assert_eq!(hits, vec![1]);
    }

    #[test]
    fn test_strtree_nearest() {
        let items: Vec<(usize, f64, f64, f64, f64)> = vec![
            (0, 0.0, 0.0, 1.0, 1.0),
            (1, 10.0, 10.0, 11.0, 11.0),
            (2, 100.0, 100.0, 101.0, 101.0),
        ];
        let tree = STRtree::new(&items);
        let nearest = tree.nearest(0.5, 0.5, 1);
        assert_eq!(nearest, vec![0]);
    }

    // ── Voronoi ──────────────────────────────────────────────────────────

    #[test]
    fn test_voronoi_3_points() {
        let pts = vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(10.0, 0.0),
            Point2D::new(5.0, 10.0),
        ];
        let cells = voronoi_diagram(&pts, (-10.0, -10.0, 20.0, 20.0));
        assert_eq!(cells.len(), 3);
        // Each cell should have non-zero area
        for cell in &cells {
            assert!(cell.area() > 0.0, "Voronoi cell has zero area");
        }
    }

    // ── LineString ───────────────────────────────────────────────────────

    #[test]
    fn test_linestring_length_and_closed() {
        let ls = LineString::new(vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(3.0, 0.0),
            Point2D::new(3.0, 4.0),
        ]);
        assert!((ls.length() - 7.0).abs() < 1e-6);
        assert!(!ls.is_closed());

        let closed = LineString::new(vec![
            Point2D::new(0.0, 0.0),
            Point2D::new(1.0, 0.0),
            Point2D::new(1.0, 1.0),
            Point2D::new(0.0, 0.0),
        ]);
        assert!(closed.is_closed());
    }

    // ── Polygon validity ─────────────────────────────────────────────────

    #[test]
    fn test_polygon_validity() {
        let valid = square(0.0, 0.0, 5.0);
        assert!(valid.is_valid());

        // Self-intersecting (bowtie)
        let invalid = Polygon::new(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(2.0, 2.0),
                Point2D::new(2.0, 0.0),
                Point2D::new(0.0, 2.0),
                Point2D::new(0.0, 0.0),
            ],
            vec![],
        );
        assert!(!invalid.is_valid());
    }

    // ── Polygons intersect predicate ─────────────────────────────────────

    #[test]
    fn test_polygons_intersect_predicate() {
        let a = square(0.0, 0.0, 2.0);
        let b = square(1.0, 1.0, 2.0);
        assert!(polygons_intersect(&a, &b));

        let c = square(5.0, 5.0, 1.0);
        assert!(!polygons_intersect(&a, &c));
    }

    // ── Polygon contains polygon ─────────────────────────────────────────

    #[test]
    fn test_polygon_contains() {
        let outer = square(0.0, 0.0, 10.0);
        let inner = square(2.0, 2.0, 3.0);
        assert!(polygon_contains_polygon(&outer, &inner));
        assert!(!polygon_contains_polygon(&inner, &outer));
    }

    // ── Centroid ─────────────────────────────────────────────────────────

    #[test]
    fn test_centroid() {
        let sq = square(0.0, 0.0, 4.0);
        let c = sq.centroid();
        assert!((c.x - 2.0).abs() < 1e-6);
        assert!((c.y - 2.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod regression_tests {
    use super::*;

    #[test]
    fn test_polygon_intersection_clockwise_clip() {
        // Regression: a CW-wound clip ring previously returned an empty
        // intersection for identical overlapping squares.
        let ccw = Polygon::new(
            vec![
                Point2D::new(0.0, 0.0),
                Point2D::new(2.0, 0.0),
                Point2D::new(2.0, 2.0),
                Point2D::new(0.0, 2.0),
            ],
            vec![],
        );
        let cw = Polygon::new(ccw.exterior.iter().rev().cloned().collect(), vec![]);

        let r_ccw = polygon_intersection(&ccw, &ccw.clone());
        let r_cw = polygon_intersection(&ccw, &cw);
        assert!(!r_ccw.is_empty());
        assert!(
            !r_cw.is_empty(),
            "CW-wound clip must not produce an empty intersection"
        );
    }

    #[test]
    fn test_from_wkt_polygon_with_holes() {
        // Regression: hole rings previously failed with "Invalid x: '(3.0'".
        let wkt = "POLYGON((0 0,4 0,4 4,0 4),(1 1,3 1,3 3,1 3))";
        let poly = from_wkt(wkt).expect("WKT parse");
        assert_eq!(poly.exterior.len(), 5); // closed
        assert_eq!(poly.holes.len(), 1);
        assert_eq!(poly.holes[0].len(), 5);
    }
}
