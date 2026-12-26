//! Area and centroid of a polygon given in map coordinates (UTM eastings and
//! northings, ~1e5..1e7) must not lose the polygon in the offset. References:
//! shapely 2.1.2 (GEOS), which sums relative to the first vertex.

use cv_geometry2d::geometry2d::{Point2D, Polygon};

const RING: [(f64, f64); 5] = [(0.1, 0.2), (1.3, 0.4), (1.1, 1.7), (0.2, 1.3), (0.1, 0.2)];
const AREA: f64 = 1.275;
const CENTROID: (f64, f64) = (0.696_732_026_143_790_7, 0.878_431_372_549_019_6);

fn at(ox: f64, oy: f64) -> Polygon {
    let ring = RING
        .iter()
        .map(|&(x, y)| Point2D::new(x + ox, y + oy))
        .collect();
    Polygon::new(ring, vec![])
}

#[test]
fn centroid_and_area_survive_a_map_offset() {
    // Before: centroid (12.14, 139.06) m from the offset instead of
    // (0.697, 0.878), i.e. 138 m outside a 1.5 m polygon, and area 1.27490.
    for (ox, oy) in [
        (0.0, 0.0),
        (1e4, 2e4),
        (448_262.3, 5_411_932.7),
        (-448_262.3, -5_411_932.7),
    ] {
        let poly = at(ox, oy);
        let ulp = f64::EPSILON * ox.abs().max(oy.abs()).max(1.0);
        let c = poly.centroid();
        let (dx, dy) = (c.x - ox - CENTROID.0, c.y - oy - CENTROID.1);
        assert!(
            dx.abs() <= 8.0 * ulp && dy.abs() <= 8.0 * ulp,
            "offset ({ox}, {oy}): centroid off by ({dx:e}, {dy:e})"
        );
        let da = poly.area() - AREA;
        assert!(
            da.abs() <= 16.0 * ulp,
            "offset ({ox}, {oy}): area off by {da:e}"
        );
        assert!(poly.signed_area() > 0.0);
    }
}

#[test]
fn small_polygon_far_away_keeps_its_orientation() {
    // A clockwise 1 mm triangle at UTM coordinates: the sign of the area
    // decides ring orientation, and rounding noise used to swamp it.
    let (ox, oy) = (448_262.3, 5_411_932.7);
    let tri = Polygon::new(
        vec![
            Point2D::new(ox, oy),
            Point2D::new(ox, oy + 1e-3),
            Point2D::new(ox + 1e-3, oy),
        ],
        vec![],
    );
    let area = tri.signed_area();
    assert!(
        (area + 5e-7).abs() < 1e-11,
        "signed area {area:e}, want -5e-7"
    );
}

/// `shapely.Polygon(square, [hole]).centroid`: a hole moves the centroid away
/// from itself, in whichever direction its ring runs.
#[test]
fn a_hole_moves_the_centroid() {
    let square = |lo: f64, hi: f64| -> Vec<Point2D> {
        [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]
            .map(|(x, y)| Point2D::new(x + 5e5, y))
            .to_vec()
    };
    let mut hole = square(1.0, 2.0);
    for _ in 0..2 {
        let c = Polygon::new(square(0.0, 4.0), vec![hole.clone()]).centroid();
        let expected = (16.0 * 2.0 - 1.5) / 15.0;
        assert!((c.x - 5e5 - expected).abs() < 1e-9, "{c:?}");
        assert!((c.y - expected).abs() < 1e-9, "{c:?}");
        hole.reverse();
    }
}
