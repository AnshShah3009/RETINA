//! Areas of an image that may be barcodes: many strong gradients, all along
//! one line.

use rayon::prelude::*;
use std::borrow::Cow;

pub(super) type Point = [f64; 2];

/// One level of an image pyramid. Pixel centres are at integer coordinates.
pub(super) struct Level<'a> {
    data: Cow<'a, [u8]>,
    pub(super) width: usize,
    pub(super) height: usize,
    /// Pixels of the image per pixel of the level.
    scale: f64,
}

/// Least width and height of a pyramid level in pixels, whichever is which:
/// hardly more than the smallest region, so that a low strip with wide bars
/// is halved as often as they need it.
const SMALLEST_LEVEL: (usize, usize) = (48, 8);

impl<'a> Level<'a> {
    /// The image and its halvings, the largest first.
    pub(super) fn pyramid(data: &'a [u8], width: usize, height: usize) -> Vec<Self> {
        let mut levels = vec![Self {
            data: Cow::Borrowed(data),
            width,
            height,
            scale: 1.0,
        }];
        while let Some(next) = levels.last().and_then(Self::halved) {
            levels.push(next);
        }
        levels
    }

    fn halved(&self) -> Option<Self> {
        let (width, height) = (self.width / 2, self.height / 2);
        let (long, short) = SMALLEST_LEVEL;
        if width.max(height) < long || width.min(height) < short {
            return None;
        }
        let mut data = vec![0u8; width * height];
        data.par_chunks_mut(width).enumerate().for_each(|(y, out)| {
            let upper = &self.data[2 * y * self.width..][..2 * width];
            let lower = &self.data[(2 * y + 1) * self.width..][..2 * width];
            for ((out, a), b) in out
                .iter_mut()
                .zip(upper.as_chunks::<2>().0)
                .zip(lower.as_chunks::<2>().0)
            {
                let sum = u16::from(a[0]) + u16::from(a[1]) + u16::from(b[0]) + u16::from(b[1]);
                *out = ((sum + 2) / 4) as u8;
            }
        });
        Some(Self {
            data: Cow::Owned(data),
            width,
            height,
            scale: 2.0 * self.scale,
        })
    }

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

    /// Adds the bilinear values at evenly spaced points from `from` to `to`.
    pub(super) fn add_line(&self, from: Point, to: Point, sums: &mut [f32]) {
        let last = sums.len().saturating_sub(1).max(1) as f64;
        let step = [0, 1].map(|k| (to[k] - from[k]) / last);
        let limits = [self.width, self.height].map(|size| size as f64 - 1.001);
        let inside = |p: Point| (0..2).all(|k| p[k] >= 0.0 && p[k] < limits[k]);
        let place = |i: usize| {
            let i = i as f64;
            [from[0] + i * step[0], from[1] + i * step[1]]
        };
        if !(inside(from) && inside(to)) {
            for (i, sum) in sums.iter_mut().enumerate() {
                *sum += self.at(place(i));
            }
            return;
        }
        let data = &self.data[..];
        for (i, sum) in sums.iter_mut().enumerate() {
            let [x, y] = place(i);
            let (x0, y0) = (x as usize, y as usize);
            let (fx, fy) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
            let at = y0 * self.width + x0;
            let mix = |at: usize| {
                let (left, right) = (f32::from(data[at]), f32::from(data[at + 1]));
                left + (right - left) * fx
            };
            let (top, bottom) = (mix(at), mix(at + self.width));
            *sum += top + (bottom - top) * fy;
        }
    }

    /// A point of the level in the image.
    pub(super) fn to_image(&self, p: Point) -> Point {
        p.map(|v| v * self.scale + (self.scale - 1.0) / 2.0)
    }

    pub(super) fn contains(&self, p: Point) -> bool {
        let inside = |v: f64, size: usize| v > -0.5 && v < size as f64 - 0.5;
        inside(p[0], self.width) && inside(p[1], self.height)
    }
}

/// An area of parallel edges, in pixels of its level.
#[derive(Debug, Clone, Copy)]
pub(super) struct Region {
    pub(super) center: Point,
    /// Direction in which the bars follow each other. Not always
    /// perpendicular to `bars`.
    pub(super) along: Point,
    /// Direction of the bars at the centre.
    pub(super) bars: Point,
    /// Bars seen at a slant meet at a point far off: one over its distance
    /// from the centre along `bars`, in pixels.
    pub(super) converge: f64,
    /// Half of the extent in the direction `along`.
    pub(super) half_width: f64,
    /// Half of the length of the bars.
    pub(super) half_height: f64,
}

impl Region {
    /// The same region in the next finer level.
    pub(super) fn finer(&self) -> Self {
        Self {
            center: self.center.map(|v| 2.0 * v + 0.5),
            converge: self.converge / 2.0,
            half_width: 2.0 * self.half_width,
            half_height: 2.0 * self.half_height,
            ..*self
        }
    }
}

/// Side of the squares over which gradients are summed.
const CELL: usize = 4;

/// Least share of the gradient energy of a cell that must agree on one
/// direction.
const LEAST_COHERENCE: f32 = 0.6;

/// Least mean of that energy, in squared grey levels per pixel.
const LEAST_ENERGY: f32 = 30.0;

/// Cosine of twice the largest angle between the edges of neighbouring cells.
const MOST_BEND: f32 = 0.94;

/// Smallest width and height of a region in pixels.
const LEAST_WIDTH: f64 = 36.0;
const LEAST_HEIGHT: f64 = 8.0;

/// The gradients of a cell: the direction of the edges as a unit vector at
/// twice their angle, and how strong they are. Strength 0 without a clear
/// direction.
#[derive(Clone, Copy, Default)]
struct Cell {
    direction: [f32; 2],
    strength: f32,
}

/// Sums of `gx²`, `gy²` and `gx gy` for each cell.
fn tensors(level: &Level, columns: usize, rows: usize) -> Vec<[f32; 3]> {
    let (w, used) = (level.width, columns * CELL);
    let mut sums = vec![[0f32; 3]; columns * rows];
    sums.par_chunks_mut(columns)
        .enumerate()
        .for_each(|(row, out)| {
            // Sums over the rows of the cells, for each column of pixels. All
            // numbers are integers below 2^24, so nothing is rounded.
            let [mut xx, mut yy, mut xy] = [(); 3].map(|_| vec![0f32; used]);
            for y in row * CELL..(row + 1) * CELL {
                let upper = &level.data[y * w..][..used + 1];
                let lower = &level.data[(y + 1) * w..][..used + 1];
                let pixels = (upper[..used].iter().zip(&upper[1..]))
                    .zip(lower[..used].iter().zip(&lower[1..]));
                let to = xx.iter_mut().zip(&mut yy).zip(&mut xy);
                for (((xx, yy), xy), ((p, q), (r, t))) in to.zip(pixels) {
                    // `map` of an array would be a call for every pixel.
                    let (p, q) = (f32::from(*p), f32::from(*q));
                    let (r, t) = (f32::from(*r), f32::from(*t));
                    let (gx, gy) = (q + t - p - r, r + t - p - q);
                    *xx += gx * gx;
                    *yy += gy * gy;
                    *xy += gx * gy;
                }
            }
            for (c, sum) in out.iter_mut().enumerate() {
                let cell = c * CELL..(c + 1) * CELL;
                *sum = [&xx, &yy, &xy].map(|v| v[cell.clone()].iter().sum());
            }
        });
    sums
}

/// Cells whose surroundings have one clear edge direction.
fn cells(level: &Level, columns: usize, rows: usize) -> Vec<Cell> {
    let sums = tensors(level, columns, rows);
    let mut cells = vec![Cell::default(); columns * rows];
    cells
        .par_chunks_mut(columns)
        .enumerate()
        .for_each(|(row, out)| {
            for (c, cell) in out.iter_mut().enumerate() {
                let mut s = [0f32; 3];
                let mut area = 0;
                for r in row.saturating_sub(1)..(row + 2).min(rows) {
                    for near in &sums[r * columns..][c.saturating_sub(1)..(c + 2).min(columns)] {
                        for (s, v) in s.iter_mut().zip(near) {
                            *s += v;
                        }
                        area += CELL * CELL;
                    }
                }
                let d = [s[0] - s[1], 2.0 * s[2]];
                let strength = (d[0] * d[0] + d[1] * d[1]).sqrt();
                // The differences above are of two pixels each.
                if strength > LEAST_COHERENCE * (s[0] + s[1])
                    && strength > 4.0 * LEAST_ENERGY * area as f32
                {
                    *cell = Cell {
                        direction: [d[0] / strength, d[1] / strength],
                        strength,
                    };
                }
            }
        });
    cells
}

/// The regions of a level, the strongest first.
pub(super) fn regions(level: &Level) -> Vec<Region> {
    let columns = (level.width - 1) / CELL;
    let rows = (level.height - 1) / CELL;
    if columns == 0 || rows == 0 {
        return Vec::new();
    }
    let cells = cells(level, columns, rows);

    let mut seen: Vec<bool> = cells.iter().map(|c| c.strength == 0.0).collect();
    let mut found = Vec::new();
    for first in 0..cells.len() {
        if seen[first] {
            continue;
        }
        seen[first] = true;
        let mut members = vec![first];
        let mut next = 0;
        while let Some(&i) = members.get(next) {
            next += 1;
            let (r, c) = (i / columns, i % columns);
            for y in r.saturating_sub(1)..(r + 2).min(rows) {
                for x in c.saturating_sub(1)..(c + 2).min(columns) {
                    let j = y * columns + x;
                    let (a, b) = (cells[i].direction, cells[j].direction);
                    if !seen[j] && a[0] * b[0] + a[1] * b[1] > MOST_BEND {
                        seen[j] = true;
                        members.push(j);
                    }
                }
            }
        }
        let strength: f32 = members.iter().map(|&i| cells[i].strength).sum();
        found.extend(shape(&cells, &members, columns).map(|region| (strength, region)));
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    found.into_iter().map(|(_, region)| region).collect()
}

/// Fits a [`Region`] to cells. `None` when they are too few.
fn shape(cells: &[Cell], members: &[usize], columns: usize) -> Option<Region> {
    let side = CELL as f64;
    if (members.len() as f64) * side * side < 0.4 * LEAST_WIDTH * LEAST_HEIGHT {
        return None;
    }
    let place = |i: usize| [i % columns, i / columns].map(|v| (v as f64 + 0.5) * side);
    let mut total = [0f64; 2];
    let (mut weight, mut center) = (0f64, [0f64; 2]);
    for &i in members {
        let (cell, p) = (cells[i], place(i));
        let w = f64::from(cell.strength);
        weight += w;
        for k in 0..2 {
            total[k] += w * f64::from(cell.direction[k]);
            center[k] += w * p[k];
        }
    }
    let center = center.map(|v| v / weight);
    let normal_angle = total[1].atan2(total[0]) / 2.0;
    let (sin, cos) = normal_angle.sin_cos();
    let (normal, bars) = ([cos, sin], [-sin, cos]);

    // Slopes over the distance `u` along the normal: of the bar angle, and of
    // the middle of the bars.
    let (mut uu, mut ud, mut uv) = (0f64, 0f64, 0f64);
    for &i in members {
        let (cell, p) = (cells[i], place(i));
        let w = f64::from(cell.strength);
        let (u, v) = (dot(sub(p, center), normal), dot(sub(p, center), bars));
        let [c, s] = cell.direction.map(f64::from);
        let off = (total[0] * s - total[1] * c).atan2(total[0] * c + total[1] * s) / 2.0;
        uu += w * u * u;
        ud += w * u * off;
        uv += w * u * v;
    }
    let slope = (uv / uu.max(1.0)).clamp(-1.0, 1.0);
    let stretch = slope.hypot(1.0);
    let along = [0, 1].map(|k| (normal[k] + slope * bars[k]) / stretch);

    let (mut us, mut vs): (Vec<f64>, Vec<f64>) = members
        .iter()
        .map(|&i| {
            let d = sub(place(i), center);
            let u = dot(d, normal);
            (u * stretch, dot(d, bars) - slope * u)
        })
        .unzip();
    let ((u0, u1), (v0, v1)) = (spread(&mut us), spread(&mut vs));
    let converge = ud / uu.max(1.0);
    let turn = converge * (u0 + u1) / 2.0 / stretch;
    let region = Region {
        center: [0, 1].map(|k| center[k] + (u0 + u1) / 2.0 * along[k] + (v0 + v1) / 2.0 * bars[k]),
        along,
        bars: [0, 1].map(|k| turn.cos() * bars[k] - turn.sin() * normal[k]),
        converge,
        half_width: (u1 - u0 + side) / 2.0,
        half_height: (v1 - v0 + side) / 2.0,
    };
    (2.0 * region.half_width >= LEAST_WIDTH && 2.0 * region.half_height >= LEAST_HEIGHT)
        .then_some(region)
}

/// Range of the values without the outermost hundredth on either side.
fn spread(values: &mut [f64]) -> (f64, f64) {
    values.sort_by(f64::total_cmp);
    let cut = values.len() / 100;
    (values[cut], values[values.len() - 1 - cut])
}

pub(super) fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

pub(super) fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

pub(super) fn cross(a: Point, b: Point) -> f64 {
    a[0] * b[1] - a[1] * b[0]
}
