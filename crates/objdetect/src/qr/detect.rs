//! Locating QR codes in an image and sampling their modules.

use super::finder::{Finder, Gray, Point, cross, distance, find, sub};
use super::{QrCode, read_symbol, symbol};
use cv_calib3d::solve_dlt_homography;
use cv_core::{CpuTensor, Error, Result};
use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

/// A QR code found in an image.
#[derive(Debug, Clone, PartialEq)]
pub struct QrDetection {
    /// Outer corners of the symbol: its own top-left, top-right, bottom-right
    /// and bottom-left. Pixel centres are at integer coordinates.
    pub corners: [(f64, f64); 4],
    /// The contents.
    pub code: QrCode,
}

/// Finds and reads QR codes, like OpenCV's `QRCodeDetector`.
///
/// Codes may be turned, tilted, mirrored and of any version; every readable
/// code of the image is returned. Dark modules on a light ground only.
///
/// ```
/// use cv_objdetect::qr::{QrDetector, QrEncoder};
///
/// let image = QrEncoder::default().encode(b"hello").unwrap().draw(5, 4).unwrap();
/// let found = QrDetector::new().detect_and_decode(&image).unwrap();
/// assert_eq!(found.len(), 1);
/// assert_eq!(found[0].code.text().unwrap(), "hello");
/// // The symbol starts after 4 light modules of 5 pixels.
/// let (x, y) = found[0].corners[0];
/// assert!((x - 19.5).abs() < 0.1 && (y - 19.5).abs() < 0.1);
/// ```
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct QrDetector {}

impl QrDetector {
    /// A detector.
    pub fn new() -> Self {
        Self {}
    }

    /// Corners of the QR codes in a `(1, H, W)` image, without reading them:
    /// see [`QrDetection::corners`]. Includes codes too damaged to be read.
    pub fn detect(&self, image: &CpuTensor<u8>) -> Result<Vec<[(f64, f64); 4]>> {
        search(image, |gray, grid| grid.recognise(gray))
    }

    /// Finds and reads the QR codes of a `(1, H, W)` image.
    pub fn detect_and_decode(&self, image: &CpuTensor<u8>) -> Result<Vec<QrDetection>> {
        search(image, |gray, grid| grid.read(gray))
    }
}

/// Runs `accept` on the grids of the image's likely symbols, best first, and
/// collects what it returns. The finder patterns of accepted symbols are not
/// used again.
fn search<T>(image: &CpuTensor<u8>, accept: impl Fn(Gray, &Grid) -> Option<T>) -> Result<Vec<T>> {
    let (width, height) = (image.shape.width, image.shape.height);
    if image.shape.channels != 1 || width == 0 || height == 0 {
        return Err(Error::InvalidInput(
            "QR code detection needs a single-channel (1, H, W) image".into(),
        ));
    }
    let gray = Gray {
        data: image.as_slice()?,
        width,
        height,
    };
    // A wide window tells large dark modules from light ones; where it finds
    // nothing, a narrow one resolves blurred patterns.
    let longest = width.max(height);
    for radius in [(longest / 12).max(8), (longest / 40).max(4)] {
        let found = search_with(gray, radius, &accept);
        if !found.is_empty() {
            return Ok(found);
        }
    }
    Ok(Vec::new())
}

/// Triples of finder patterns examined per image. A sheet of a hundred codes
/// needs two hundred; this bounds the time an image full of patterns that
/// belong to no code can take.
const MOST_TRIALS: usize = 10_000;

fn search_with<T>(gray: Gray, radius: usize, accept: &impl Fn(Gray, &Grid) -> Option<T>) -> Vec<T> {
    let finders = find(gray, radius);
    let mut used = vec![false; finders.len()];
    let mut found = Vec::new();
    let mut trials = 0;
    for t in triples(&finders) {
        if t.corners.iter().any(|&(i, _)| used[i]) {
            continue;
        }
        trials += 1;
        if trials > MOST_TRIALS {
            break;
        }
        let Some(grid) = Grid::locate(gray, &finders, &t) else {
            continue;
        };
        if let Some(value) = accept(gray, &grid) {
            found.push(value);
            t.corners.iter().for_each(|&(i, _)| used[i] = true);
        }
    }
    found
}

/// Three finder patterns that may belong to one symbol: top-left, top-right
/// and bottom-left, each with the index of its own top-left corner.
struct Triple {
    corners: [(usize, usize); 3],
    /// Modules between the pattern centres, estimated from the module sizes.
    span: f64,
    /// How unlikely: far from a square, and large.
    misfit: f64,
}

/// Corner `k` of a finder pattern when its top-left corner is `turn`.
fn corner(f: &Finder, turn: usize, k: usize) -> Point {
    f.corners[(turn + k) % 4]
}

/// Where a finder pattern sees another point: its own turn that brings the
/// point to the right, the distance to it in modules, and the slope.
struct View {
    turn: usize,
    modules: f64,
    slope: f64,
}

/// Pixels to modules from the centre of `f`, along its first two edges, with
/// the perspective of its outline.
fn own_axes(f: &Finder) -> Option<Matrix3<f64>> {
    let square = [[-3.5, -3.5], [3.5, -3.5], [3.5, 3.5], [-3.5, 3.5]];
    solve_dlt_homography(&f.corners, &square)
}

/// How the pattern `f` with the axes `own_axes(f)` sees `target`.
fn view(f: &Finder, axes: Option<&Matrix3<f64>>, target: Point) -> Option<View> {
    // In modules from the pattern's centre, along its first two edges.
    let turns = |[u, v]: Point| {
        let (turn, along, across) = if u.abs() >= v.abs() {
            (if u > 0.0 { 0 } else { 2 }, u.abs(), v.abs())
        } else {
            (if v > 0.0 { 1 } else { 3 }, v.abs(), u.abs())
        };
        View {
            turn,
            modules: along,
            slope: across / along,
        }
    };
    let edge = |i: usize, j: usize| sub(f.corners[i], f.corners[j]);
    let mean = |a: Point, b: Point| [(a[0] + b[0]) / 14.0, (a[1] + b[1]) / 14.0];
    let (x, y) = (mean(edge(1, 0), edge(2, 3)), mean(edge(3, 0), edge(2, 1)));
    let det = cross(x, y);
    if det <= 0.0 {
        return None;
    }
    let d = sub(target, f.center);
    let flat = turns([cross(d, y) / det, cross(x, d) / det]);
    // The pattern's own perspective, extrapolated: better on tilted symbols,
    // worse on small ones.
    let tilted = axes.and_then(|h| {
        let here = h * Vector3::new(f.center[0], f.center[1], 1.0);
        let there = h * Vector3::new(target[0], target[1], 1.0);
        // Not beyond the horizon.
        (here.z * there.z > 0.0).then(|| turns([there.x / there.z, there.y / there.z]))
    });
    Some(match tilted {
        Some(t) if t.slope < flat.slope && (0.4..2.5).contains(&(t.modules / flat.modules)) => t,
        _ => flat,
    })
}

/// Largest slope of the line between two patterns as either sees it. Zero on
/// a flat symbol.
const MOST_SLOPE: f64 = 0.6;

/// A finder pattern next to another: index, own turn, distance in modules,
/// slope.
type Neighbour = (usize, usize, f64, f64);

/// Patterns considered in each direction from one.
const MOST_NEIGHBOURS: usize = 12;

/// The likely triples, best first.
fn triples(finders: &[Finder]) -> Vec<Triple> {
    let axes: Vec<_> = finders.iter().map(own_axes).collect();
    let mut out = Vec::new();
    for (a, corner_a) in finders.iter().enumerate() {
        // Patterns to the right of (index 0) and below (1) each of the four
        // ways to see `a` upright.
        let mut sides: [[Vec<Neighbour>; 2]; 4] = Default::default();
        for (b, other) in finders.iter().enumerate() {
            let sizes = corner_a.module / other.module;
            if a == b || !(0.3..3.3).contains(&sizes) {
                continue;
            }
            let (Some(there), Some(back)) = (
                view(corner_a, axes[a].as_ref(), other.center),
                view(other, axes[b].as_ref(), corner_a.center),
            ) else {
                continue;
            };
            let (turn, slope) = (there.turn, there.slope.max(back.slope));
            let modules = (there.modules * back.modules).sqrt();
            if slope > MOST_SLOPE || !(8.0..250.0).contains(&modules) {
                continue;
            }
            // It sees `a` to its left.
            let other_turn = (back.turn + 2) % 4;
            sides[turn][0].push((b, other_turn, modules, slope));
            // Below: seen upright, this pattern's top edge points a quarter
            // turn counter-clockwise of `d`.
            sides[(turn + 3) % 4][1].push((b, (other_turn + 3) % 4, modules, slope));
        }
        // The nearest and straightest: a sheet of a thousand codes would
        // otherwise give a hundred million triples.
        for near in sides.iter_mut().flatten() {
            let far = |p: &Neighbour| p.2 * (1.0 + p.3);
            near.sort_by(|p, q| far(p).total_cmp(&far(q)));
            near.truncate(MOST_NEIGHBOURS);
        }
        for (turn, [right, below]) in sides.iter().enumerate() {
            for &(b, turn_b, nb, slope_b) in right {
                for &(c, turn_c, nc, slope_c) in below {
                    let stretch = (nb / nc).ln().abs();
                    if b == c || stretch > 0.6 {
                        continue;
                    }
                    let span = (nb + nc) / 2.0;
                    out.push(Triple {
                        corners: [(a, turn), (b, turn_b), (c, turn_c)],
                        span,
                        // Between the patterns of several codes there are
                        // squares too: the smallest first.
                        misfit: stretch + slope_b + slope_c + span.ln() / 2.0,
                    });
                }
            }
        }
    }
    out.sort_by(|a, b| a.misfit.total_cmp(&b.misfit));
    out
}

/// Where a symbol's modules are in the image.
struct Grid {
    side: usize,
    /// Module coordinates (the symbol spans `0..side`) to pixels.
    to_image: Matrix3<f64>,
    /// Finder patterns, for the grey level between dark and light.
    levels: [(Point, f64); 3],
}

fn project(h: &Matrix3<f64>, x: f64, y: f64) -> Point {
    let q = h * Vector3::new(x, y, 1.0);
    [q.x / q.z, q.y / q.z]
}

impl Grid {
    /// Measures the symbol of three finder patterns: its size, then its
    /// position with the help of the alignment patterns. `None` when there is
    /// no symbol: no timing patterns between the finder patterns.
    fn locate(gray: Gray, finders: &[Finder], t: &Triple) -> Option<Self> {
        let [a, b, c] = t.corners.map(|(i, turn)| (&finders[i], turn));
        let mut sides = Vec::new();
        for (from, to, end) in [(a, b, [0.5, 6.5]), (a, c, [6.5, 0.5])] {
            if let Some(n) = count_timing(gray, from, to, end) {
                sides.push(n);
            }
        }
        sides.push(t.span + 7.0);
        let mut versions: Vec<usize> = Vec::new();
        for n in sides {
            let v = ((n - 17.0) / 4.0).round();
            if (1.0..=40.0).contains(&v) && !versions.contains(&(v as usize)) {
                versions.push(v as usize);
            }
        }
        let mut best: Option<(f64, Self)> = None;
        let mut i = 0;
        while i < versions.len() {
            let version = versions[i];
            i += 1;
            let Some(grid) = Self::from_finders(symbol::side(version), [a, b, c]) else {
                continue;
            };
            // Versions from 7 on are written next to the finder patterns.
            if let Some(v) = grid.stated_version(gray)
                && !versions.contains(&v)
            {
                versions.push(v);
            }
            let wrong = grid.timing_errors(gray);
            if best.as_ref().is_none_or(|b| wrong < b.0) {
                best = Some((wrong, grid));
            }
        }
        let (wrong, mut grid) = best?;
        if wrong > 0.25 {
            return None;
        }
        grid.align(gray, [a, b, c]);
        Some(grid)
    }

    /// The grid through the twelve corners of the finder patterns.
    fn from_finders(side: usize, finders: [(&Finder, usize); 3]) -> Option<Self> {
        let (modules, pixels) = finder_corners(side, finders);
        Some(Self {
            side,
            to_image: solve_dlt_homography(&modules, &pixels)?,
            levels: finders.map(|(f, _)| (f.center, f.level)),
        })
    }

    /// The grey level between dark and light at `p`: the plane through the
    /// three finder patterns.
    fn level(&self, p: Point) -> f64 {
        let [(a, la), (b, lb), (c, lc)] = self.levels;
        let (ab, ac, d) = (sub(b, a), sub(c, a), sub(p, a));
        let det = cross(ab, ac);
        la + (lb - la) * cross(d, ac) / det + (lc - la) * cross(ab, d) / det
    }

    /// Whether module `(x, y)` is dark at its centre.
    fn is_dark(&self, gray: Gray, x: usize, y: usize) -> bool {
        let p = project(&self.to_image, x as f64 + 0.5, y as f64 + 0.5);
        f64::from(gray.at(p)) < self.level(p)
    }

    /// The share of timing modules with the wrong colour. A module's colour
    /// is judged against its two neighbours along the pattern, which holds
    /// where blur leaves little of the difference.
    fn timing_errors(&self, gray: Gray) -> f64 {
        let n = self.side;
        let mut wrong = 0;
        for vertical in [false, true] {
            let values: Vec<f32> = (6..n - 6)
                .map(|i| {
                    let (x, y) = if vertical { (6, i) } else { (i, 6) };
                    gray.at(project(&self.to_image, x as f64 + 0.5, y as f64 + 0.5))
                })
                .collect();
            for (i, v) in values.windows(3).enumerate() {
                // The first window's middle is module 7, a light one.
                let dark = 2.0 * v[1] < v[0] + v[2];
                wrong += usize::from(dark != (i % 2 == 1));
            }
        }
        wrong as f64 / (2 * (n - 14)) as f64
    }

    fn stated_version(&self, gray: Gray) -> Option<usize> {
        if self.side < symbol::side(6) {
            return None;
        }
        [0, 1].into_iter().find_map(|copy| {
            let bits = (0..18).fold(0u32, |bits, i| {
                let (x, y) = symbol::version_modules(self.side, i)[copy];
                bits | u32::from(self.is_dark(gray, x, y)) << i
            });
            symbol::read_version(bits)
        })
    }

    /// Refits the grid with the alignment patterns that can be found: the
    /// bottom-right one, then the others.
    fn align(&mut self, gray: Gray, finders: [(&Finder, usize); 3]) {
        let version = (self.side - 17) / 4;
        let mut centers = symbol::alignment_centers(version);
        let Some(last) = centers.pop() else {
            return;
        };
        let contrast = finders.map(|(f, _)| f.contrast).iter().sum::<f64>() / 3.0;
        let (mut modules, mut pixels) = finder_corners(self.side, finders);
        // The finder patterns fix the far corner to a few modules only.
        for (centers, reach) in [(vec![last], 1.0 + self.side as f64 / 25.0), (centers, 1.5)] {
            let found: Vec<_> = centers
                .into_par_iter()
                .filter_map(|c| Some((c, self.find_alignment(gray, c, reach, contrast)?)))
                .collect();
            if found.is_empty() {
                continue;
            }
            for (c, p) in found {
                modules.push([c.0 as f64 + 0.5, c.1 as f64 + 0.5]);
                pixels.push(p);
            }
            if let Some(h) = solve_dlt_homography(&modules, &pixels) {
                self.to_image = h;
            }
        }
    }

    /// Centre in the image of the alignment pattern at module `center`,
    /// searched up to `reach` modules around its expected place.
    fn find_alignment(
        &self,
        gray: Gray,
        center: (usize, usize),
        reach: f64,
        contrast: f64,
    ) -> Option<Point> {
        let (cx, cy) = (center.0 as f64 + 0.5, center.1 as f64 + 0.5);
        let expected = project(&self.to_image, cx, cy);
        // The pattern's 25 modules relative to its centre: the ring of light
        // ones and the dark ones around and inside it.
        let mut light = Vec::new();
        let mut dark = Vec::new();
        for dy in -2i32..=2 {
            for dx in -2i32..=2 {
                let p = project(&self.to_image, cx + f64::from(dx), cy + f64::from(dy));
                let d = sub(p, expected);
                if dx.abs().max(dy.abs()) == 1 {
                    light.push(d);
                } else {
                    dark.push(d);
                }
            }
        }
        let mean = |at: Point, offsets: &[Point]| {
            let sum: f32 = offsets
                .iter()
                .map(|d| gray.at([at[0] + d[0], at[1] + d[1]]))
                .sum();
            f64::from(sum) / offsets.len() as f64
        };
        let score = |at: Point| mean(at, &light) - mean(at, &dark);
        // One module along each axis, in pixels.
        let ex = sub(
            project(&self.to_image, cx + 0.5, cy),
            project(&self.to_image, cx - 0.5, cy),
        );
        let ey = sub(
            project(&self.to_image, cx, cy + 0.5),
            project(&self.to_image, cx, cy - 0.5),
        );
        let at = |u: f64, v: f64| {
            [
                expected[0] + u * ex[0] + v * ey[0],
                expected[1] + u * ex[1] + v * ey[1],
            ]
        };
        let mut best = (f64::MIN, 0.0, 0.0);
        let steps = (reach * 3.0).ceil() as i32;
        for j in -steps..=steps {
            for i in -steps..=steps {
                let (u, v) = (f64::from(i) / 3.0, f64::from(j) / 3.0);
                let s = score(at(u, v));
                if s > best.0 {
                    best = (s, u, v);
                }
            }
        }
        let mut step = 1.0 / 6.0;
        while step > 0.02 {
            let (_, u, v) = best;
            for (du, dv) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                let (u, v) = (u + du * step, v + dv * step);
                let s = score(at(u, v));
                if s > best.0 {
                    best = (s, u, v);
                }
            }
            if best.1 == u && best.2 == v {
                step /= 2.0;
            }
        }
        if best.0 <= 0.6 * contrast {
            return None;
        }

        // In a sharp image the score is as high over most of a module, and the
        // search above ends anywhere in there. The middle of that range is
        // where the light ring stands out from the dark centre. Both stay in
        // the pattern for a shift of one module, so its surroundings do not
        // move the result. Blur weakens the centre and is no reason to give it
        // up; dirt or a reflection may hide it, and the score of the whole
        // pattern has to do then.
        let ring = |p: Point| mean(p, &light) - f64::from(gray.at(p));
        let (_, mut u, mut v) = best;
        let seen = ring(at(u, v)) > 0.25 * contrast;
        let height = |u: f64, v: f64| {
            let p = at(u, v);
            if seen { ring(p) } else { score(p) }
        };
        for _ in 0..2 {
            u += middle(|d| height(u + d, v));
            v += middle(|d| height(u, v + d));
        }
        Some(at(u, v))
    }

    /// The outer corners of the symbol.
    fn corners(&self) -> [(f64, f64); 4] {
        let n = self.side as f64;
        [(0.0, 0.0), (n, 0.0), (n, n), (0.0, n)].map(|(x, y)| {
            let p = project(&self.to_image, x, y);
            (p[0], p[1])
        })
    }

    /// The mean grey level of the middle of each module.
    fn sample(&self, gray: Gray) -> Vec<f32> {
        let n = self.side;
        (0..n * n)
            .into_par_iter()
            .with_min_len(1000)
            .map(|i| {
                let (x, y) = ((i % n) as f64 + 0.5, (i / n) as f64 + 0.5);
                [(0.0, 0.0), (-0.2, 0.0), (0.2, 0.0), (0.0, -0.2), (0.0, 0.2)]
                    .iter()
                    .map(|(dx, dy)| gray.at(project(&self.to_image, x + dx, y + dy)))
                    .sum::<f32>()
                    / 5.0
            })
            .collect()
    }

    /// The symbol's corners if its format information can be read, as it is
    /// or mirrored.
    fn recognise(&self, gray: Gray) -> Option<[(f64, f64); 4]> {
        let wrong = |modules: &[bool]| {
            let copy = |c| super::format_of(modules, self.side, c).2;
            copy(0).min(copy(1))
        };
        let modules = colours(&self.sample(gray), self.side);
        let (plain, mirrored) = (wrong(&modules), wrong(&transposed(&modules, self.side)));
        let mut corners = self.corners();
        if mirrored < plain {
            corners.swap(1, 3);
        }
        (plain.min(mirrored) <= 3).then_some(corners)
    }

    /// Reads the symbol, mirrored if need be.
    fn read(&self, gray: Gray) -> Option<QrDetection> {
        let version = (self.side - 17) / 4;
        let values = self.sample(gray);
        SHARPENING.iter().find_map(|&amount| {
            let modules = colours(&sharpened(&values, self.side, amount), self.side);
            let mut corners = self.corners();
            let code = read_symbol(&modules, version).or_else(|| {
                corners.swap(1, 3);
                read_symbol(&transposed(&modules, self.side), version)
            })?;
            Some(QrDetection { corners, code })
        })
    }
}

/// Amounts of sharpening to read a symbol with, in turn. In an image blurred
/// over half a module or more, single modules hardly stand out from their
/// neighbours.
const SHARPENING: [f32; 3] = [0.0, 0.6, 1.2];

/// `values` with `amount` times each one's difference from the mean of its
/// four neighbours added.
fn sharpened(values: &[f32], n: usize, amount: f32) -> Vec<f32> {
    if amount == 0.0 {
        return values.to_vec();
    }
    (0..n * n)
        .map(|i| {
            let (x, y) = (i % n, i / n);
            let v = values[i];
            // Modules at the edge have the light quiet zone next to them,
            // whose level is not known: leave that side out.
            let around = [
                (x > 0).then(|| values[i - 1]),
                (x + 1 < n).then(|| values[i + 1]),
                (y > 0).then(|| values[i - n]),
                (y + 1 < n).then(|| values[i + n]),
            ];
            let difference: f32 = around.iter().flatten().map(|a| v - a).sum();
            v + amount * difference / 4.0
        })
        .collect()
}

fn transposed(modules: &[bool], n: usize) -> Vec<bool> {
    (0..n * n).map(|i| modules[i % n * n + i / n]).collect()
}

/// The colour of each module, `true` for dark: darker than the middle between
/// the extremes nearby, which follows uneven light. The masks see to it that
/// both colours are nearby.
fn colours(values: &[f32], n: usize) -> Vec<bool> {
    let low = extremes(values, n, f32::min);
    let high = extremes(values, n, f32::max);
    values
        .iter()
        .zip(low.iter().zip(&high))
        .map(|(&v, (&low, &high))| v < (low + high) / 2.0)
        .collect()
}

/// Modules on each side of one over which [`colours`] looks for the
/// darkest and lightest.
const NEARBY: usize = 4;

/// The minimum or maximum (`pick`) over the square of modules around each.
fn extremes(values: &[f32], n: usize, pick: fn(f32, f32) -> f32) -> Vec<f32> {
    let pass = |values: &[f32]| -> Vec<f32> {
        // Filters the rows and transposes.
        let mut out = vec![0.0; n * n];
        for y in 0..n {
            let row = &values[y * n..(y + 1) * n];
            for x in 0..n {
                let near = &row[x.saturating_sub(NEARBY)..(x + NEARBY + 1).min(n)];
                out[x * n + y] = near.iter().copied().fold(row[x], pick);
            }
        }
        out
    };
    pass(&pass(values))
}

/// The middle of the range around 0 in which `height` is more than half of its
/// value at 0, which must be positive, looking up to 1 away in both directions.
fn middle(height: impl Fn(f64) -> f64) -> f64 {
    const STEP: f64 = 0.1;
    let half = height(0.0) / 2.0;
    let end = |direction: f64| {
        let mut before = 2.0 * half;
        for i in 1..=10 {
            let d = STEP * f64::from(i);
            let here = height(direction * d);
            if here < half {
                return direction * (d - STEP * (half - here) / (before - here));
            }
            before = here;
        }
        direction
    };
    (end(-1.0) + end(1.0)) / 2.0
}

/// The outer corners of the three finder patterns: module coordinates in a
/// symbol of `side` modules, and pixels.
fn finder_corners(side: usize, finders: [(&Finder, usize); 3]) -> (Vec<Point>, Vec<Point>) {
    let far = side as f64 - 7.0;
    let mut modules = Vec::with_capacity(12);
    let mut pixels = Vec::with_capacity(12);
    for ((f, turn), (x0, y0)) in finders
        .into_iter()
        .zip([(0.0, 0.0), (far, 0.0), (0.0, far)])
    {
        for (k, (x, y)) in [(0.0, 0.0), (7.0, 0.0), (7.0, 7.0), (0.0, 7.0)]
            .into_iter()
            .enumerate()
        {
            modules.push([x0 + x, y0 + y]);
            pixels.push(corner(f, turn, k));
        }
    }
    (modules, pixels)
}

/// Counts the modules of a side along the timing pattern between two finder
/// patterns. The pattern starts in the bottom-right module of `from` and ends
/// at `end`, in modules of `to`.
fn count_timing(
    gray: Gray,
    from: (&Finder, usize),
    to: (&Finder, usize),
    end: Point,
) -> Option<f64> {
    let local = |(f, turn): (&Finder, usize), p: Point| {
        let square = [[0.0, 0.0], [7.0, 0.0], [7.0, 7.0], [0.0, 7.0]];
        let h = solve_dlt_homography(&square, &[0, 1, 2, 3].map(|k| corner(f, turn, k)))?;
        Some(project(&h, p[0], p[1]))
    };
    let start = local(from, [6.5, 6.5])?;
    let stop = local(to, end)?;
    if !gray.contains(start) || !gray.contains(stop) {
        return None;
    }
    let steps = (distance(start, stop) / (from.0.module.min(to.0.module) / 5.0)).ceil();
    // Swings between dark and light: a change of direction counts once the
    // grey level has moved by an eighth of the contrast from the extreme.
    let least = (from.0.contrast.min(to.0.contrast) / 8.0) as f32;
    let (mut darkening, mut extreme, mut changes) = (true, f32::MAX, 0);
    for i in 0..=steps as usize {
        let t = i as f64 / steps;
        let v = gray.at([
            start[0] + t * (stop[0] - start[0]),
            start[1] + t * (stop[1] - start[1]),
        ]);
        if if darkening { v < extreme } else { v > extreme } {
            extreme = v;
        } else if (v - extreme).abs() > least {
            darkening = !darkening;
            extreme = v;
            changes += 1;
        }
    }
    // From module 6 to module `side - 7`.
    Some(f64::from(changes) + 13.0)
}
