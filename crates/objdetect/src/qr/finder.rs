//! Finder patterns in an image: the three nested squares at the corners of a
//! QR code.

use rayon::prelude::*;

pub(super) type Point = [f64; 2];

/// A `u8` image; pixel centres are at integer coordinates.
#[derive(Clone, Copy)]
pub(super) struct Gray<'a> {
    pub(super) data: &'a [u8],
    pub(super) width: usize,
    pub(super) height: usize,
}

impl Gray<'_> {
    /// Bilinear value at `p`, the nearest border value outside.
    pub(super) fn at(&self, p: Point) -> f32 {
        let x = (p[0] as f32).clamp(0.0, (self.width - 1) as f32);
        let y = (p[1] as f32).clamp(0.0, (self.height - 1) as f32);
        let (x0, y0) = (x as usize, y as usize);
        let (x1, y1) = ((x0 + 1).min(self.width - 1), (y0 + 1).min(self.height - 1));
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let v = |x: usize, y: usize| f32::from(self.data[y * self.width + x]);
        let top = v(x0, y0) + (v(x1, y0) - v(x0, y0)) * fx;
        let bottom = v(x0, y1) + (v(x1, y1) - v(x0, y1)) * fx;
        top + (bottom - top) * fy
    }

    pub(super) fn contains(&self, p: Point) -> bool {
        p[0] >= -0.5
            && p[1] >= -0.5
            && p[0] <= self.width as f64 - 0.5
            && p[1] <= self.height as f64 - 0.5
    }
}

/// A finder pattern.
#[derive(Debug, Clone, Copy)]
pub(super) struct Finder {
    pub(super) center: Point,
    /// Outer corners of the 7x7-module square, clockwise in the image.
    pub(super) corners: [Point; 4],
    /// Mean module size in pixels.
    pub(super) module: f64,
    /// Grey level between dark and light.
    pub(super) level: f64,
    /// Light minus dark.
    pub(super) contrast: f64,
}

/// Dark pixels: more than [`DARKER_BY`] below the mean of the surrounding
/// `2 radius + 1` square. Returns 1 for dark.
fn dark_pixels(gray: Gray, radius: usize) -> Vec<u8> {
    // Larger windows would overflow the 32-bit sums.
    let radius = radius.min(1500);
    let (w, h) = (gray.width, gray.height);
    let mut dark = vec![0u8; w * h];
    let band = h.div_ceil(4 * rayon::current_num_threads()).max(16);
    dark.par_chunks_mut(w * band)
        .enumerate()
        .for_each(|(b, out)| {
            let row = |y: usize| &gray.data[y * w..(y + 1) * w];
            let first = b * band;
            // Sums of the window's rows for each column.
            let mut columns = vec![0u32; w];
            let mut sums = vec![0u32; w];
            for y in first.saturating_sub(radius)..(first + radius).min(h) {
                for (c, &v) in columns.iter_mut().zip(row(y)) {
                    *c += u32::from(v);
                }
            }
            for (i, out) in out.chunks_mut(w).enumerate() {
                let y = first + i;
                if y + radius < h {
                    for (c, &v) in columns.iter_mut().zip(row(y + radius)) {
                        *c += u32::from(v);
                    }
                }
                if i > 0 && y > radius {
                    for (c, &v) in columns.iter_mut().zip(row(y - radius - 1)) {
                        *c -= u32::from(v);
                    }
                }
                let rows = (y + radius).min(h - 1) + 1 - y.saturating_sub(radius);
                let mut sum: u32 = columns[..radius.min(w)].iter().sum();
                for (x, out) in sums.iter_mut().enumerate() {
                    if x + radius < w {
                        sum += columns[x + radius];
                    }
                    if x > radius {
                        sum -= columns[x - radius - 1];
                    }
                    *out = sum;
                }
                let area = |x: usize| {
                    let columns = (x + radius).min(w - 1) + 1 - x.saturating_sub(radius);
                    (rows * columns) as u32
                };
                let is_dark =
                    |v: u8, area: u32, sum: u32| u8::from((u32::from(v) + DARKER_BY) * area < sum);
                // The windows of the middle columns are whole.
                let middle = radius.min(w)..w.saturating_sub(radius).max(radius.min(w));
                let source = row(y);
                for x in (0..middle.start).chain(middle.end..w) {
                    out[x] = is_dark(source[x], area(x), sums[x]);
                }
                let whole = (rows * (2 * radius + 1)) as u32;
                for ((out, &v), &sum) in out[middle.clone()]
                    .iter_mut()
                    .zip(&source[middle.clone()])
                    .zip(&sums[middle])
                {
                    *out = is_dark(v, whole, sum);
                }
            }
        });
    dark
}

/// Keeps the noise of flat areas from counting as dark.
const DARKER_BY: u32 = 3;

/// Whether five runs are 1:1:3:1:1, each off by at most `slack` modules (the
/// middle one by twice that).
fn is_finder_ratio(runs: [f64; 5], slack: f64) -> bool {
    let module = runs.iter().sum::<f64>() / 7.0;
    let narrow = [runs[0], runs[1], runs[3], runs[4]];
    module >= 0.9
        && narrow.iter().all(|r| (r - module).abs() <= slack * module)
        && (runs[2] - 3.0 * module).abs() <= 2.0 * slack * module
}

/// The runs of a finder pattern through `(x, y)` along `(dx, dy)`, from the
/// dark run at that pixel outwards: five lengths, and the position of the
/// middle of the central run relative to the pixel. Runs longer than `most`
/// pixels end the search.
fn runs_through(
    dark: &[u8],
    (w, h): (usize, usize),
    (x, y): (usize, usize),
    (dx, dy): (isize, isize),
    most: f64,
) -> Option<([f64; 5], f64)> {
    let mut runs = [0.0; 5];
    let mut halves = [0.0; 2];
    for (side, half) in halves.iter_mut().enumerate() {
        let sign = if side == 0 { -1 } else { 1 };
        let (mut px, mut py) = (x as isize, y as isize);
        for ring in 0..3 {
            let want = u8::from(ring != 1);
            let mut length = 0.0;
            while px >= 0
                && py >= 0
                && (px as usize) < w
                && (py as usize) < h
                && dark[py as usize * w + px as usize] == want
            {
                length += 1.0;
                if length > most {
                    return None;
                }
                px += sign * dx;
                py += sign * dy;
            }
            if length == 0.0 {
                return None;
            }
            match ring {
                0 => *half = length,
                _ if side == 0 => runs[2 - ring] = length,
                _ => runs[2 + ring] = length,
            }
        }
    }
    // The pixel itself is in both halves.
    runs[2] = halves[0] + halves[1] - 1.0;
    Some((runs, (halves[1] - halves[0]) / 2.0))
}

/// Finder patterns of an image, in reading order. Pixels are told dark from
/// light by the mean of the `2 radius + 1` square around them.
pub(super) fn find(gray: Gray, radius: usize) -> Vec<Finder> {
    let (w, h) = (gray.width, gray.height);
    let dark = dark_pixels(gray, radius);

    // Rows with the 1:1:3:1:1 rhythm: centre column and pattern width.
    let hits: Vec<(usize, usize, f64)> = (0..h)
        .into_par_iter()
        .with_min_len(16)
        .flat_map_iter(|y| {
            let row = &dark[y * w..(y + 1) * w];
            let mut hits = Vec::new();
            // Ends of the last runs, the current one last.
            let mut starts = [0usize; 6];
            let mut seen = 0;
            let mut previous = 0u8;
            for x in 0..=w {
                let value = row.get(x).copied().unwrap_or(0);
                if value == previous {
                    continue;
                }
                previous = value;
                starts.rotate_left(1);
                starts[5] = x;
                seen += 1;
                // A dark run has just ended.
                if value == 0 && seen >= 6 {
                    let runs = [0, 1, 2, 3, 4].map(|i| (starts[i + 1] - starts[i]) as f64);
                    if is_finder_ratio(runs, 0.75) {
                        hits.push((
                            (starts[2] + starts[3]) / 2,
                            y,
                            (starts[5] - starts[0]) as f64,
                        ));
                    }
                }
            }
            hits
        })
        .collect();

    let mut found: Vec<Finder> = Vec::new();
    for (x, y, width) in hits {
        let near = |f: &Finder| {
            let d = (f.center[0] - x as f64)
                .abs()
                .max((f.center[1] - y as f64).abs());
            d < 2.0 * f.module
        };
        if found.iter().any(near) {
            continue;
        }
        let Some((column, dy)) = runs_through(&dark, (w, h), (x, y), (0, 1), 1.5 * width) else {
            continue;
        };
        if !is_finder_ratio(column, 0.75) {
            continue;
        }
        let y = (y as f64 + dy).round() as usize;
        let Some((row, dx)) = runs_through(&dark, (w, h), (x, y), (1, 0), 1.5 * width) else {
            continue;
        };
        if !is_finder_ratio(row, 0.75) {
            continue;
        }
        let (row, column) = (row.iter().sum::<f64>(), column.iter().sum::<f64>());
        if row > 4.0 * column || column > 4.0 * row {
            continue;
        }
        // The same rhythm on the diagonals, which rules out most else; not on
        // patterns so small that a diagonal has too few pixels.
        let middle = (x as f64 + dx).round() as usize;
        let diagonal = |direction| {
            runs_through(&dark, (w, h), (middle, y), direction, 1.5 * width)
                .is_some_and(|(runs, _)| is_finder_ratio(runs, 0.75))
        };
        if width > 17.0 && !(diagonal((1, 1)) && diagonal((1, -1))) {
            continue;
        }
        let center = [x as f64 + dx, y as f64];
        if let Some(finder) = outline(gray, center, row.max(column) / 7.0)
            && !found
                .iter()
                .any(|f| distance(f.center, finder.center) < 2.0 * f.module)
        {
            found.push(finder);
        }
    }
    found
}

pub(super) fn distance(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Rays cast from the centre to locate the outline.
const RAYS: usize = 64;

/// Measures the pattern around `center`: along each ray the grey level
/// crosses from dark to light, dark and light again; the last crossing is a
/// point of the outline, to a fraction of a pixel. Four lines through those
/// points give the corners. `module` is the module size to about 50 %.
fn outline(gray: Gray, center: Point, module: f64) -> Option<Finder> {
    // A few rays show most false patterns for what they are.
    cast_rays(gray, center, module, RAYS / 8)?;
    let (dark, light, points) = cast_rays(gray, center, module, RAYS)?;
    let corners = fit_quad(&points, center)?;
    Some(Finder {
        center: intersection((corners[0], corners[2]), (corners[1], corners[3]))?,
        corners,
        module: (quad_area(&corners) / 49.0).sqrt(),
        level: f64::from((light + dark) / 2.0),
        contrast: f64::from(light - dark),
    })
}

/// The dark and light grey levels around `center`, and the points where
/// `rays` rays leave the pattern; `None` when fewer than three quarters of
/// them cross a pattern's rings.
fn cast_rays(
    gray: Gray,
    center: Point,
    module: f64,
    rays: usize,
) -> Option<(f32, f32, Vec<Point>)> {
    let step = (module / 6.0).max(0.25);
    // Half the diagonal of a pattern whose modules are half as large again.
    let samples = (3.5 * 1.5 * std::f64::consts::SQRT_2 * module / step).ceil() as usize + 1;
    let directions: Vec<Point> = (0..rays)
        .map(|i| {
            let (s, c) = (std::f64::consts::TAU * i as f64 / rays as f64).sin_cos();
            [c, s]
        })
        .collect();
    let mut profiles = vec![0f32; rays * samples];
    for (profile, d) in profiles.chunks_mut(samples).zip(&directions) {
        for (i, v) in profile.iter_mut().enumerate() {
            let r = i as f64 * step;
            *v = gray.at([center[0] + r * d[0], center[1] + r * d[1]]);
        }
    }

    // Dark at the centre; light as the median of the brightest on each ray.
    let dark = {
        let inner = ((module / step) as usize).clamp(1, samples);
        let sum: f32 = profiles.chunks(samples).flat_map(|p| &p[..inner]).sum();
        sum / (rays * inner) as f32
    };
    let mut brightest: Vec<f32> = profiles
        .chunks(samples)
        .map(|p| p.iter().copied().fold(0.0, f32::max))
        .collect();
    brightest.sort_by(f32::total_cmp);
    let light = brightest[rays / 2];
    if light - dark < 10.0 {
        return None;
    }
    let level = (light + dark) / 2.0;

    let mut points = Vec::with_capacity(rays);
    for (profile, d) in profiles.chunks(samples).zip(&directions) {
        let mut crossings = [0.0; 3];
        let mut n = 0;
        for i in 1..samples {
            let (a, b) = (profile[i - 1], profile[i]);
            // Dark to light at the first and third crossing.
            let crossed = if n % 2 == 0 {
                a < level && b >= level
            } else {
                a >= level && b < level
            };
            if crossed {
                let part = f64::from((level - a) / (b - a));
                crossings[n] = ((i - 1) as f64 + part) * step;
                n += 1;
                if n == 3 {
                    break;
                }
            }
        }
        let [inner, middle, outer] = crossings;
        // 1.5, 2.5 and 3.5 modules from the centre, up to blur and tilt.
        if n == 3
            && (0.25..0.62).contains(&(inner / outer))
            && (0.52..0.9).contains(&(middle / outer))
        {
            points.push([center[0] + outer * d[0], center[1] + outer * d[1]]);
        }
    }
    if points.len() < rays * 3 / 4 {
        return None;
    }
    Some((dark, light, points))
}

fn quad_area(q: &[Point; 4]) -> f64 {
    (0..4)
        .map(|i| {
            let (a, b) = (q[i], q[(i + 1) % 4]);
            a[0] * b[1] - a[1] * b[0]
        })
        .sum::<f64>()
        .abs()
        / 2.0
}

/// Intersection of the lines through two pairs of points.
fn intersection(a: (Point, Point), b: (Point, Point)) -> Option<Point> {
    let (da, db) = (sub(a.1, a.0), sub(b.1, b.0));
    let det = cross(da, db);
    if det.abs() < 1e-9 {
        return None;
    }
    let t = cross(sub(b.0, a.0), db) / det;
    Some([a.0[0] + t * da[0], a.0[1] + t * da[1]])
}

pub(super) fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

pub(super) fn cross(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}

/// The quadrilateral through outline points given in clockwise order around
/// `center`: corners clockwise.
fn fit_quad(points: &[Point], center: Point) -> Option<[Point; 4]> {
    let farthest = |score: &dyn Fn(Point) -> f64| {
        (0..points.len()).max_by(|&a, &b| score(points[a]).total_cmp(&score(points[b])))
    };
    // Two opposite corners, then the extremes on either side of the diagonal.
    let first = farthest(&|p| distance(p, center))?;
    let third = farthest(&|p| distance(p, points[first]))?;
    let diagonal = sub(points[third], points[first]);
    let second = farthest(&|p| -cross(diagonal, sub(p, points[first])))?;
    let fourth = farthest(&|p| cross(diagonal, sub(p, points[first])))?;
    let mut corners = [first, second, third, fourth].map(|i| points[i]);

    // Lines through the points of each side, away from its ends; twice, as
    // the first corners are only the nearest rays.
    for _ in 0..2 {
        let mut lines = [([0.0; 2], [0.0; 2]); 4];
        for (i, line) in lines.iter_mut().enumerate() {
            let (a, b) = (corners[i], corners[(i + 1) % 4]);
            let along = sub(b, a);
            let length2 = along[0] * along[0] + along[1] * along[1];
            if length2 < 1.0 {
                return None;
            }
            let on_side: Vec<Point> = points
                .iter()
                .copied()
                .filter(|&p| {
                    let d = sub(p, a);
                    let t = (d[0] * along[0] + d[1] * along[1]) / length2;
                    (0.1..0.9).contains(&t) && cross(along, d).abs() < 0.15 * length2
                })
                .collect();
            *line = fit_line(&on_side)?;
        }
        for i in 0..4 {
            corners[i] = intersection(lines[(i + 3) % 4], lines[i])?;
        }
    }
    // Every corner a right turn, and no farther out than a tilted square's.
    let convex = (0..4).all(|i| {
        let (a, b, c) = (corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4]);
        cross(sub(b, a), sub(c, b)) > 0.0
    });
    let reach = points
        .iter()
        .map(|&p| distance(p, center))
        .fold(0.0, f64::max);
    (convex && corners.iter().all(|&c| distance(c, center) < 1.5 * reach)).then_some(corners)
}

/// Least-squares line: two points of it.
fn fit_line(points: &[Point]) -> Option<(Point, Point)> {
    if points.len() < 3 {
        return None;
    }
    let fit = |points: &[Point]| {
        let n = points.len() as f64;
        let mx = points.iter().map(|p| p[0]).sum::<f64>() / n;
        let my = points.iter().map(|p| p[1]).sum::<f64>() / n;
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        for p in points {
            let (x, y) = (p[0] - mx, p[1] - my);
            xx += x * x;
            xy += x * y;
            yy += y * y;
        }
        let angle = 0.5 * (2.0 * xy).atan2(xx - yy);
        ([mx, my], [mx + angle.cos(), my + angle.sin()])
    };
    let line = fit(points);
    // Once more without the points that lie off the line.
    let off = |p: &Point| cross(sub(line.1, line.0), sub(*p, line.0)).abs();
    let spread = (points.iter().map(|p| off(p).powi(2)).sum::<f64>() / points.len() as f64).sqrt();
    let good: Vec<Point> = points
        .iter()
        .copied()
        .filter(|p| off(p) <= 1.5 * spread + 1e-9)
        .collect();
    Some(if good.len() >= 3 { fit(&good) } else { line })
}
