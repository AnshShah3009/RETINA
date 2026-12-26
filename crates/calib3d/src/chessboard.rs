//! Detection of the inner corners of a chessboard.
//!
//! 1. Candidates are the saddle points of the smoothed image around which dark and bright
//!    alternate four times. Each has the directions of the two edges that cross in it.
//! 2. A grid grows from a candidate to its neighbours along these edges. An edge between two
//!    corners of a board has one side dark and the other bright over its whole length.
//! 3. Where the pattern fits into a grid without a hole, and at one place only, is the board.
//! 4. Each corner, refined to a fraction of a pixel, must be where those around it say.
//!
//! Every step looks at one square at a time. So neither other things in the image matter nor a
//! lens that bends the lines of the board.

use std::collections::{HashMap, VecDeque};

use cv_imgproc::corner_subpix::corner_subpix;
use image::GrayImage;
use nalgebra::{Point2, SMatrix, SVector, Vector2};
use rayon::prelude::*;

use crate::Result;

/// Longest side of the image that is searched first. In larger ones the edges of a board are
/// often softer than the few pixels in which a corner is recognised, and the search is slower.
const FIRST_SIDE: u32 = 1280;
/// Least difference between dark and bright around a corner.
const MIN_CONTRAST: f64 = 16.0;
/// Candidates closer than this are the same corner.
const MIN_DISTANCE: f64 = 3.0;
/// Largest ratio between the sides of neighbouring squares. A side that points away from the
/// camera, d sides from it, is (d + 2) / d times as long in the image as the next one: 1.4
/// times at 5 sides.
const MAX_RATIO: f64 = 1.6;
/// How far a corner may be from where those around it say, in sides of a square, before it is
/// refined a second time.
const DOUBTFUL: f64 = 0.05;
/// The same for a board that is refused.
const WRONG: f64 = 0.15;

/// Find the inner corners of a chessboard, refined to a fraction of a pixel.
///
/// The board needs a bright margin around it, may be turned and tilted, and
/// must be visible as a whole. Other things in the image and a distorting lens do no harm.
///
/// `pattern_size` is (columns, rows) of inner corners. The result has them row by row, in the
/// order of `cv::findChessboardCorners`: rows turn clockwise into columns, and the square next
/// to the first corner is dark. That leaves two orders for a board that looks the same after
/// half a turn, and the first corner is then the one closer to the origin.
///
/// # Errors
/// A pattern of less than two columns or rows, or no such board in the image. A larger board
/// is not such a board, as nothing tells which part of it is meant. Neither is one with a corner
/// more than 0.15 squares away from where its neighbours put it.
///
/// ```
/// use cv_calib3d::find_chessboard_corners;
/// use image::{GrayImage, Luma};
///
/// // 8 x 6 squares of 20 pixels have 7 x 5 inner corners.
/// let board = GrayImage::from_fn(240, 200, |x, y| {
///     let (column, row) = (x / 20, y / 20);
///     let inside = (2..10).contains(&column) && (2..8).contains(&row);
///     Luma([if inside && (column + row) % 2 == 0 { 30 } else { 220 }])
/// });
/// let corners = find_chessboard_corners(&board, (7, 5)).unwrap();
/// assert_eq!(corners.len(), 35);
/// assert!((corners[0].x - 59.5).abs() < 0.2 && (corners[0].y - 59.5).abs() < 0.2);
/// assert!(find_chessboard_corners(&board, (6, 5)).is_err());
/// ```
pub fn find_chessboard_corners(
    image: &GrayImage,
    pattern_size: (usize, usize),
) -> Result<Vec<Point2<f64>>> {
    let (cols, rows) = pattern_size;
    if cols < 2 || rows < 2 {
        return Err(cv_core::Error::InvalidInput(format!(
            "pattern_size must be at least (2, 2), got ({cols}, {rows})"
        )));
    }

    // Level i has half the size of level i - 1.
    let mut levels = vec![image.clone()];
    let side = |image: &GrayImage| image.width().max(image.height());
    while side(&levels[levels.len() - 1]) > FIRST_SIDE {
        levels.push(cv_imgproc::pyr_down(&levels[levels.len() - 1]));
    }
    let first = levels.len() - 1;
    // Small squares need more pixels, soft edges fewer.
    let mut order: Vec<usize> = (0..=first).rev().collect();
    if side(&levels[first]) >= 320 {
        levels.push(cv_imgproc::pyr_down(&levels[first]));
        order.push(first + 1);
    }

    for level in order {
        let Some(mut corners) = find_in(&levels[level], pattern_size) else {
            continue;
        };
        let mut window = 5;
        let mut regular = refine(&levels[level], &mut corners, cols, window)?;
        for finer in levels[..level].iter().rev() {
            for corner in &mut corners {
                *corner *= 2.0;
            }
            // The same part of the board: its edges are twice as wide in pixels.
            window *= 2;
            regular = regular && refine(finer, &mut corners, cols, window)?;
        }
        if regular {
            return Ok(corners);
        }
    }
    Err(cv_core::Error::AlgorithmError(format!(
        "the image shows no whole chessboard of {cols} x {rows} inner corners"
    )))
}

/// [`corner_subpix`] with a window of at most `window` that stays away from the other corners.
///
/// A corner that ends far from where the others say it is starts again from there. `false` if
/// one is still too far from there at the end.
fn refine(
    image: &GrayImage,
    corners: &mut [Point2<f64>],
    cols: usize,
    window: usize,
) -> Result<bool> {
    let row = corners.chunks(cols).flat_map(|row| row.windows(2));
    let across = row.map(|w| (w[0] - w[1]).norm());
    let down = corners
        .iter()
        .zip(&corners[cols..])
        .map(|(a, b)| (a - b).norm());
    let spacing = across.chain(down).fold(f64::INFINITY, f64::min);
    let window = ((spacing / 4.0) as usize).clamp(2, window);
    let refined = |corners: &mut [Point2<f64>]| corner_subpix(image, corners, window, 40, 1e-3);
    refined(corners)?;

    let mut expected: Vec<_> = (0..corners.len())
        .map(|i| Expected::of(corners, cols, i))
        .collect();
    let mut stays = vec![false; corners.len()];
    loop {
        // The worst first, as it spoils what the others say about their neighbours.
        let worst = (0..corners.len())
            .filter(|&i| !stays[i])
            .filter_map(|i| Some((i, expected[i].as_ref()?)))
            .filter(|(_, expected)| expected.off > DOUBTFUL)
            .max_by(|a, b| a.1.off.total_cmp(&b.1.off));
        let Some((i, &Expected { at, side, off })) = worst else {
            break;
        };
        stays[i] = true;
        let mut again = [at];
        refined(&mut again)?;
        // corner_subpix gives back the start, in f32, where it finds nothing nearby.
        let found = again[0] != at.cast::<f32>().cast::<f64>();
        if found && (again[0] - at).norm() < off * side {
            corners[i] = again[0];
            // No other corner lies in a block of 3 x 3 with this one.
            let near = |j: usize| {
                (j % cols)
                    .abs_diff(i % cols)
                    .max((j / cols).abs_diff(i / cols))
            };
            for j in (0..corners.len()).filter(|&j| near(j) <= 2) {
                expected[j] = Expected::of(corners, cols, j);
            }
        }
    }
    Ok(expected.iter().flatten().all(|corner| corner.off <= WRONG))
}

/// Where a corner should be, as the up to 8 corners around it say.
struct Expected {
    at: Point2<f64>,
    /// The mean side of the squares there.
    side: f64,
    /// How far the corner is from `at`, in sides.
    off: f64,
}

impl Expected {
    /// `None` for patterns of two columns or rows, which have too few corners around one.
    ///
    /// A homography is exact for a tilted board and a quadratic polynomial follows the bend of
    /// a strong lens. The one that comes closer to corner `i` counts.
    fn of(corners: &[Point2<f64>], cols: usize, i: usize) -> Option<Self> {
        let rows = corners.len() / cols;
        if cols < 3 || rows < 3 {
            return None;
        }
        // The 3 x 3 corners around it, or those next to it at the border.
        let (column, row) = (i % cols, i / cols);
        let first = |at: usize, length: usize| at.saturating_sub(1).min(length - 3);
        let (left, top) = (first(column, cols), first(row, rows));
        let corner = |c: usize, r: usize| corners[(top + r) * cols + left + c];
        // From one end of a diagonal to the other, along the border.
        let side =
            ((corner(2, 0) - corner(0, 0)).norm() + (corner(2, 2) - corner(2, 0)).norm()) / 4.0;

        // Position on the board and in the image, with the corner itself as the origin of both.
        let own = (column - left, row - top);
        let around: Vec<([f64; 2], Vector2<f64>)> = (0..9)
            .map(|k| (k % 3, k / 3))
            .filter(|&at| at != own)
            .map(|(c, r)| {
                let on_board = [c as f64 - own.0 as f64, r as f64 - own.1 as f64];
                (on_board, (corner(c, r) - corners[i]) / side)
            })
            .collect();
        let nearest = [by_homography(&around), by_polynomial(&around)]
            .into_iter()
            .flatten()
            .filter(|shift| shift.norm().is_finite())
            .min_by(|a, b| a.norm().total_cmp(&b.norm()))?;
        Some(Self {
            at: corners[i] + nearest * side,
            side,
            off: nearest.norm(),
        })
    }
}

/// The image of the origin by (u, v) = (a x + b y + c, d x + e y + f) / (g x + h y + 1), fitted
/// to pairs of (x, y) and (u, v).
fn by_homography(pairs: &[([f64; 2], Vector2<f64>)]) -> Option<Vector2<f64>> {
    let mut normal = SMatrix::<f64, 8, 8>::zeros();
    let mut right = SVector::<f64, 8>::zeros();
    for &([x, y], p) in pairs {
        for (equation, value) in [
            ([x, y, 1.0, 0.0, 0.0, 0.0, -p.x * x, -p.x * y], p.x),
            ([0.0, 0.0, 0.0, x, y, 1.0, -p.y * x, -p.y * y], p.y),
        ] {
            let equation = SVector::from(equation);
            normal.ger(1.0, &equation, &equation, 1.0);
            right.axpy(value, &equation, 1.0);
        }
    }
    let h = normal.cholesky()?.solve(&right);
    Some(Vector2::new(h[2], h[5]))
}

/// The image of the origin by two polynomials of degree 2 in x and y, fitted to the same pairs.
fn by_polynomial(pairs: &[([f64; 2], Vector2<f64>)]) -> Option<Vector2<f64>> {
    let mut normal = SMatrix::<f64, 6, 6>::zeros();
    let mut right = SMatrix::<f64, 6, 2>::zeros();
    for &([x, y], p) in pairs {
        let terms = SVector::from([1.0, x, y, x * x, x * y, y * y]);
        normal.ger(1.0, &terms, &terms, 1.0);
        right.ger(1.0, &terms, &p, 1.0);
    }
    let fit = normal.cholesky()?.solve(&right);
    Some(Vector2::new(fit[(0, 0)], fit[(0, 1)]))
}

fn find_in(image: &GrayImage, (cols, rows): (usize, usize)) -> Option<Vec<Point2<f64>>> {
    let corners = candidates(image);
    if corners.len() < cols * rows {
        return None;
    }
    let links = links(image, &corners);
    let steps: Vec<Option<[f64; 2]>> = (0..corners.len())
        .map(|i| steps(&corners, &links, i))
        .collect();
    let mut used = vec![false; corners.len()];
    // Corners inside a grid first. The others only matter for a pattern of two rows.
    for inside in [true, false] {
        for seed in 0..corners.len() {
            if used[seed] || steps[seed].is_some() != inside {
                continue;
            }
            let grid = grow(image, &corners, &links, seed, steps[seed]);
            for &corner in grid.values() {
                used[corner] = true;
            }
            if let Some(found) = arrange(image, &corners, &grid, (cols, rows)) {
                return Some(found);
            }
        }
    }
    None
}

// ── Candidates ───────────────────────────────────────────────────────────────

struct Corner {
    at: Vector2<f64>,
    /// Unit vectors along the two edges that cross here; the signs mean nothing.
    edges: [Vector2<f64>; 2],
}

/// Everything that looks like an inner corner, the most distinct first.
fn candidates(image: &GrayImage) -> Vec<Corner> {
    let (width, height) = (image.width() as usize, image.height() as usize);
    if width < 16 || height < 16 {
        return Vec::new();
    }
    let smooth = smooth(
        &smooth(
            &image
                .as_raw()
                .iter()
                .map(|&v| f32::from(v))
                .collect::<Vec<_>>(),
            width,
        ),
        width,
    );

    // The determinant of the second derivatives is negative at a saddle point and most so in
    // the middle of a corner, however blurred it is.
    let mut saddle = vec![0f32; width * height];
    saddle
        .par_chunks_mut(width)
        .enumerate()
        .filter(|(y, _)| (2..height - 2).contains(y))
        .for_each(|(y, out)| {
            let row = |dy: isize| {
                let start = y.wrapping_add_signed(dy) * width;
                &smooth[start..start + width]
            };
            let (above, here, below) = (row(-1), row(0), row(1));
            for x in 2..width - 2 {
                let xx = here[x - 1] - 2.0 * here[x] + here[x + 1];
                let yy = above[x] - 2.0 * here[x] + below[x];
                let xy = 0.25 * (below[x + 1] - below[x - 1] - above[x + 1] + above[x - 1]);
                out[x] = xy * xy - xx * yy;
            }
        });
    let threshold = saddle.iter().copied().fold(0.0, f32::max) * 0.003;
    if threshold <= 0.0 {
        return Vec::new();
    }

    let mut found: Vec<(f32, Corner)> = (2..height - 2)
        .into_par_iter()
        .flat_map_iter(|y| {
            let saddle = &saddle;
            (2..width - 2).filter_map(move |x| {
                let value = saddle[y * width + x];
                let highest = || {
                    let rows = (y - 1..=y + 1).map(|y| &saddle[y * width + x - 1..][..3]);
                    rows.flatten().all(|&other| other <= value)
                };
                if value <= threshold || !highest() {
                    return None;
                }
                let at = Vector2::new(x as f64, y as f64);
                Some((
                    value,
                    Corner {
                        at,
                        edges: crossing_edges(image, at)?,
                    },
                ))
            })
        })
        .collect();
    found.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut corners: Vec<Corner> = Vec::new();
    let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (_, corner) in found {
        let cell = |v: f64| (v / MIN_DISTANCE) as i64;
        let (x, y) = (cell(corner.at.x), cell(corner.at.y));
        let near = (x - 1..=x + 1).flat_map(|x| (y - 1..=y + 1).map(move |y| (x, y)));
        let taken = near
            .filter_map(|c| cells.get(&c))
            .flatten()
            .any(|&i| (corners[i].at - corner.at).norm() < MIN_DISTANCE);
        if !taken {
            cells.entry((x, y)).or_default().push(corners.len());
            corners.push(corner);
        }
    }
    corners
}

/// The binomial filter of 5 x 5 pixels; the border stays 0.
fn smooth(image: &[f32], width: usize) -> Vec<f32> {
    let filter = |v: [f32; 5]| (v[0] + v[4] + 4.0 * (v[1] + v[3]) + 6.0 * v[2]) / 16.0;
    let height = image.len() / width;
    let mut across = vec![0f32; image.len()];
    across
        .par_chunks_mut(width)
        .zip(image.par_chunks(width))
        .for_each(|(out, row)| {
            for (out, v) in out[2..].iter_mut().zip(row.windows(5)) {
                *out = filter([v[0], v[1], v[2], v[3], v[4]]);
            }
        });
    let mut both = vec![0f32; image.len()];
    both.par_chunks_mut(width)
        .enumerate()
        .filter(|(y, _)| (2..height - 2).contains(y))
        .for_each(|(y, out)| {
            for (x, out) in out.iter_mut().enumerate() {
                *out = filter([0, 1, 2, 3, 4].map(|i| across[(y + i - 2) * width + x]));
            }
        });
    both
}

/// Bilinear sample of `image`, `None` outside.
fn sample(image: &GrayImage, p: Vector2<f64>) -> Option<f64> {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let inside = p.x >= 0.0 && p.y >= 0.0 && p.x < (width - 1) as f64 && p.y < (height - 1) as f64;
    if !inside {
        return None;
    }
    let (x, y) = (p.x as usize, p.y as usize);
    let (fx, fy) = (p.x - x as f64, p.y - y as f64);
    let at = |x: usize, y: usize| f64::from(image.as_raw()[y * width + x]);
    let above = at(x, y) * (1.0 - fx) + at(x + 1, y) * fx;
    let below = at(x, y + 1) * (1.0 - fx) + at(x + 1, y + 1) * fx;
    Some(above * (1.0 - fy) + below * fy)
}

/// The directions of the two edges that cross at `p`, or `None` if it is no inner corner.
///
/// On a circle around one the brightness crosses its middle four times, on two lines through
/// the centre. Around the outer corner of a square it does so twice.
fn crossing_edges(image: &GrayImage, p: Vector2<f64>) -> Option<[Vector2<f64>; 2]> {
    [3.0, 4.5, 6.0]
        .into_iter()
        .find_map(|radius| edges_on_circle(image, p, radius))
}

fn edges_on_circle(image: &GrayImage, p: Vector2<f64>, radius: f64) -> Option<[Vector2<f64>; 2]> {
    const N: usize = 24;
    let direction = |i: f64| {
        let (sin, cos) = (i * std::f64::consts::TAU / N as f64).sin_cos();
        Vector2::new(cos, sin)
    };
    let mut circle = [0.0; N];
    for (i, value) in circle.iter_mut().enumerate() {
        *value = sample(image, p + direction(i as f64) * radius)?;
    }
    let low = circle.iter().copied().fold(f64::INFINITY, f64::min);
    let high = circle.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if high - low < MIN_CONTRAST {
        return None;
    }
    let middle = 0.5 * (low + high);
    let mut crossings = [Vector2::zeros(); 4];
    let mut count = 0;
    for i in 0..N {
        let (a, b) = (circle[i] - middle, circle[(i + 1) % N] - middle);
        if (a > 0.0) != (b > 0.0) {
            *crossings.get_mut(count)? = direction(i as f64 + a / (a - b));
            count += 1;
        }
    }
    let [a, b, c, d] = crossings;
    // Opposite ones are on a line, up to 25 degrees.
    if count != 4 || a.dot(&c) > -0.9 || b.dot(&d) > -0.9 {
        return None;
    }
    Some([(a - c).normalize(), (b - d).normalize()])
}

// ── The grid ─────────────────────────────────────────────────────────────────

/// Column and row of corners, in a frame of its own.
type Grid = HashMap<(i32, i32), usize>;

fn cross(a: Vector2<f64>, b: Vector2<f64>) -> f64 {
    a.x * b.y - a.y * b.x
}

/// Which side of the line from `p` to `q` is brighter: 1 for the right one as seen in the image
/// with y down, -1 for the left one, and `None` if that is not the same all along.
fn bright_side(image: &GrayImage, p: Vector2<f64>, q: Vector2<f64>) -> Option<f64> {
    let along = q - p;
    let length = along.norm();
    let across = Vector2::new(-along.y, along.x) / length * (0.15 * length).max(1.5);
    let mut differences = [0.0; 5];
    for (i, difference) in differences.iter_mut().enumerate() {
        let on_line = p + along * (0.2 + 0.15 * i as f64);
        *difference = sample(image, on_line + across)? - sample(image, on_line - across)?;
    }
    let mean = differences.iter().sum::<f64>() / 5.0;
    let same = differences.iter().all(|d| d * mean > 0.0);
    (same && mean.abs() > 0.5 * MIN_CONTRAST).then(|| mean.signum())
}

/// The neighbours of a corner along its first edge, against it, and the same for the second.
type Links = [Option<usize>; 4];

/// The way along an edge of `corner` that [`Links`] has at `slot`.
fn direction(corner: &Corner, slot: usize) -> Vector2<f64> {
    corner.edges[slot / 2] * if slot.is_multiple_of(2) { 1.0 } else { -1.0 }
}

/// Which corners are neighbours on a board. Only those count that are so from both sides:
/// from a corner in the background the way often leads to the board, but not back.
fn links(image: &GrayImage, corners: &[Corner]) -> Vec<Links> {
    let mut cells: Cells = HashMap::new();
    for (i, corner) in corners.iter().enumerate() {
        cells.entry(cell(corner.at)).or_default().push(i);
    }
    let ahead: Vec<Links> = (0..corners.len())
        .into_par_iter()
        .map(|i| [0, 1, 2, 3].map(|slot| neighbour(image, corners, &cells, i, slot)))
        .collect();
    let mutual =
        |i: usize| ahead[i].map(|next| next.filter(|&next| ahead[next].contains(&Some(i))));
    (0..corners.len()).map(mutual).collect()
}

/// Corners by the part of the image they are in.
type Cells = HashMap<(i32, i32), Vec<usize>>;

fn cell(p: Vector2<f64>) -> (i32, i32) {
    const SIDE: f64 = 32.0;
    ((p.x / SIDE).floor() as i32, (p.y / SIDE).floor() as i32)
}

/// The next corner from corner `from` in the direction of `slot`.
fn neighbour(
    image: &GrayImage,
    corners: &[Corner],
    cells: &Cells,
    from: usize,
    slot: usize,
) -> Option<usize> {
    // Behind a few others there is no neighbour.
    const MOST: usize = 8;
    let start = corners[from].at;
    let direction = direction(&corners[from], slot);
    // Up to 17 degrees: the directions come from a small circle.
    let widest = 0.3;
    let is_next = |i: usize| {
        let step = (corners[i].at - start).normalize();
        corners[i].edges.iter().any(|e| e.dot(&step).abs() > 0.9)
            && bright_side(image, start, corners[i].at).is_some()
    };

    // The corners ahead that are more than `near` and at most `far` away, by distance.
    let between = |near: f64, far: f64| {
        let ends = [near, far].map(|along| start + direction * along);
        let side = Vector2::repeat(widest * far);
        let low = cell(ends[0].inf(&ends[1]) - side);
        let high = cell(ends[0].sup(&ends[1]) + side);
        let mut ahead: Vec<(f64, usize)> = (low.0..=high.0)
            .flat_map(|x| (low.1..=high.1).map(move |y| (x, y)))
            .filter_map(|place| cells.get(&place))
            .flatten()
            .filter_map(|&i| {
                let step = corners[i].at - start;
                let along = step.dot(&direction);
                let close = along > MIN_DISTANCE && cross(direction, step).abs() < widest * along;
                (close && along > near && along <= far).then_some((along, i))
            })
            .collect();
        ahead.sort_by(|a, b| a.0.total_cmp(&b.0));
        ahead
    };

    let largest = f64::from(image.width().max(image.height()));
    let mut seen = 0;
    let mut reach = 0.0;
    while reach < largest && seen < MOST {
        // From one arc to the next, each twice as far.
        let (near, far) = (reach, if reach == 0.0 { 40.0 } else { 2.0 * reach });
        reach = far;
        let mut ahead = between(near, far);
        ahead.truncate(MOST - seen);
        seen += ahead.len();
        if let Some(&(along, next)) = ahead.iter().find(|&&(_, i)| is_next(i)) {
            // It may be noise on the edge to the neighbour, which is more distinct. The corner
            // after that is further away, and the edge changes its sides before it.
            let others = between(along, MAX_RATIO * along)
                .into_iter()
                .map(|(_, i)| i);
            let stronger = others.filter(|&i| i < next && is_next(i)).min();
            return Some(stronger.unwrap_or(next));
        }
    }
    None
}

/// Whether two sides of squares next to each other can have these lengths.
fn similar(a: f64, b: f64) -> bool {
    a < MAX_RATIO * b && b < MAX_RATIO * a
}

/// The distance to the neighbours along either edge, for a corner with four that lie as those
/// inside a board do.
fn steps(corners: &[Corner], links: &[Links], corner: usize) -> Option<[f64; 2]> {
    let length = |slot: usize| {
        let next = links[corner][slot]?;
        Some((corners[next].at - corners[corner].at).norm())
    };
    let along = |slot: usize| {
        let (ahead, back) = (length(slot)?, length(slot + 1)?);
        similar(ahead, back).then_some(0.5 * (ahead + back))
    };
    Some([along(0)?, along(2)?])
}

/// All corners that links connect with `seed`, by steps that change little in length. `steps`
/// has the first ones along the edges of the seed, if they are known.
fn grow(
    image: &GrayImage,
    corners: &[Corner],
    links: &[Links],
    seed: usize,
    steps: Option<[f64; 2]>,
) -> Grid {
    // Of the two ways along the other edge, the one that is clockwise from `slot`.
    let clockwise = |corner: usize, slot: usize| {
        let other = 2 - slot / 2 * 2;
        let corner = &corners[corner];
        let ahead = cross(direction(corner, slot), direction(corner, other)) > 0.0;
        if ahead { other } else { other + 1 }
    };
    let mut grid = Grid::from([((0, 0), seed)]);
    let mut taken = vec![false; corners.len()];
    taken[seed] = true;
    // The bright side of the edge to the right of (0, 0), once it is known.
    let mut first = None;
    // With the slots of the ways to the right and down, and the last steps in a row and in a
    // column.
    let steps = steps.map_or([None; 2], |steps| steps.map(Some));
    let mut queue = VecDeque::from([((0, 0), seed, 0, clockwise(seed, 0), steps)]);
    while let Some(((column, row), corner, right, down, steps)) = queue.pop_front() {
        // Slot ^ 1 is the opposite way.
        for ((x, y), slot) in [
            ((1, 0), right),
            ((-1, 0), right ^ 1),
            ((0, 1), down),
            ((0, -1), down ^ 1),
        ] {
            let place = (column + x, row + y);
            let Some(next) = links[corner][slot] else {
                continue;
            };
            if grid.contains_key(&place) || taken[next] {
                continue;
            }
            let axis = usize::from(x == 0);
            let length = (corners[next].at - corners[corner].at).norm();
            if steps[axis].is_some_and(|step| !similar(step, length)) {
                continue;
            }
            // Dark and bright change sides from each edge to the next one, and between the
            // edges of a row and those of a column.
            let Some(side) = bright_side(image, corners[corner].at, corners[next].at) else {
                continue;
            };
            let (left, top) = (column.min(place.0), row.min(place.1));
            let even = (left + top).rem_euclid(2) == 0;
            // Along the axis, and then for a row.
            let side = side * f64::from(x + y) * if even == (x != 0) { 1.0 } else { -1.0 };
            if *first.get_or_insert(side) != side {
                continue;
            }
            let Some(back) = links[next].iter().position(|&link| link == Some(corner)) else {
                continue;
            };
            taken[next] = true;
            grid.insert(place, next);
            let along = back ^ 1;
            // The way along the positive axis.
            let ahead = if x + y > 0 { along } else { along ^ 1 };
            let (right, down) = if x != 0 {
                (ahead, clockwise(next, ahead))
            } else {
                (clockwise(next, ahead) ^ 1, ahead)
            };
            let mut steps = steps;
            steps[axis] = Some(length);
            queue.push_back((place, next, right, down, steps));
        }
    }
    grid
}

/// The corners of the pattern in a grid, in OpenCV's order.
///
/// Other things at the rim of a board may have joined the grid, so it can be larger. But the
/// pattern must fit into it at one place only. A larger board has several.
fn arrange(
    image: &GrayImage,
    corners: &[Corner],
    grid: &Grid,
    (cols, rows): (usize, usize),
) -> Option<Vec<Point2<f64>>> {
    if grid.len() < cols * rows {
        return None;
    }
    let mut shapes = vec![(cols, rows), (rows, cols)];
    shapes.dedup();
    let whole = |&(left, top, width, height): &(i32, i32, usize, usize)| {
        let columns = left..left + width as i32;
        columns
            .flat_map(|c| (top..top + height as i32).map(move |r| (c, r)))
            .all(|place| grid.contains_key(&place))
    };
    let mut fitting = shapes
        .into_iter()
        .flat_map(|(width, height)| grid.keys().map(move |&(c, r)| (c, r, width, height)))
        .filter(whole);
    let (left, top, width, height) = fitting.next()?;
    if fitting.next().is_some() {
        return None;
    }
    let at = |c: usize, r: usize| corners[grid[&(left + c as i32, top + r as i32)]].at;

    // The colours change sides from each edge to the next, along it and across.
    for row in 0..height {
        for column in 0..width {
            let sign = if (row + column) % 2 == 0 { 1.0 } else { -1.0 };
            let first = bright_side(image, at(0, 0), at(1, 0))?;
            if column + 1 < width
                && bright_side(image, at(column, row), at(column + 1, row))? != sign * first
            {
                return None;
            }
            if row + 1 < height
                && bright_side(image, at(column, row), at(column, row + 1))? != -sign * first
            {
                return None;
            }
        }
    }

    // The four turns of the grid that keep its sense of rotation.
    let turned = |turn: usize, c: usize, r: usize| match turn {
        0 => at(c, r),
        1 => at(width - 1 - r, c),
        2 => at(width - 1 - c, height - 1 - r),
        _ => at(r, height - 1 - c),
    };
    let fits = |turn: &usize| {
        (if turn.is_multiple_of(2) {
            (width, height)
        } else {
            (height, width)
        }) == (cols, rows)
    };
    let dark_first = |turn: usize| {
        // The square between the first four corners is on the right of the first row.
        bright_side(image, turned(turn, 0, 0), turned(turn, 1, 0)) == Some(-1.0)
    };
    let from_origin = |turn: usize| {
        let first = turned(turn, 0, 0);
        first.x + first.y
    };
    let turn = (0..4).filter(fits).min_by(|&a, &b| {
        let dark = dark_first(b).cmp(&dark_first(a));
        dark.then(from_origin(a).total_cmp(&from_origin(b)))
    })?;
    let places = (0..rows).flat_map(|r| (0..cols).map(move |c| (c, r)));
    Some(
        places
            .map(|(c, r)| Point2::from(turned(turn, c, r)))
            .collect(),
    )
}
