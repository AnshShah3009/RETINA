//! Drawing triangle meshes into depth and colour images on the CPU.

use std::sync::Mutex;

use cv_core::mesh::TriangleMesh;
use cv_core::{Error, Result};
use nalgebra::Point3;

use crate::gaussian_splatting::Camera;

/// How the triangles are coloured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Shading {
    /// All white, for a mask.
    White,
    /// Each triangle in the colour of its first vertex.
    Flat,
    /// The colours of the vertices blended over the triangle, corrected for
    /// perspective.
    #[default]
    Smooth,
}

/// Which side of the triangles is drawn. The front is where the vertices run
/// counterclockwise, so where the face normal points.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Faces {
    #[default]
    Both,
    Front,
    Back,
}

/// How [`draw_mesh`] draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MeshStyle {
    pub shading: Shading,
    pub faces: Faces,
}

/// A rendered depth and colour image.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshImage {
    pub width: usize,
    pub height: usize,
    /// Distance along the viewing direction, row by row; infinite where
    /// nothing is drawn.
    pub depth: Vec<f32>,
    /// Colour, row by row, in the range of the vertex colours.
    pub color: Vec<[f32; 3]>,
}

impl MeshImage {
    /// A black image with nothing in it.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            depth: vec![f32::INFINITY; width * height],
            color: vec![[0.0; 3]; width * height],
        }
    }
}

/// Render a mesh as `camera` sees it.
///
/// The camera is the one the Gaussian splats use, so both land on the same
/// pixels: it looks along `+z` with `y` down, and pixel centres have whole
/// coordinates. A mesh without colours is drawn white. Triangles are cut at
/// `camera.near`, and nothing is drawn from `camera.far` on. Triangles with a
/// non-finite vertex are left out.
///
/// This is OpenCV 5's `triangleRasterize`, which has its image centre at half
/// the size, half a pixel from the last whole pixel centre: use
/// `cx = width / 2 - 0.5` for the same picture. Unlike there, a triangle that
/// reaches behind the camera is cut instead of being drawn wrongly.
///
/// # Errors
///
/// [`Error::InvalidInput`] if a face refers to a missing vertex, the number of
/// colours differs from the number of vertices, or the camera has a focal
/// length or `near` that is not positive, or `far` not beyond `near`.
///
/// # Example
///
/// ```
/// use cv_core::{CameraIntrinsicsF32, mesh::TriangleMesh};
/// use cv_rendering::{Camera, MeshStyle, render_mesh};
/// use nalgebra::Point3;
///
/// // A triangle 2 m in front of the camera.
/// let mesh = TriangleMesh::with_vertices_and_faces(
///     vec![
///         Point3::new(-1.0, -1.0, 2.0),
///         Point3::new(1.0, 1.0, 2.0),
///         Point3::new(1.0, -1.0, 2.0),
///     ],
///     vec![[0, 1, 2]],
/// );
/// let camera = Camera::from(CameraIntrinsicsF32::new(8.0, 8.0, 4.0, 4.0, 9, 9));
/// let image = render_mesh(&mesh, &camera, MeshStyle::default())?;
/// assert_eq!(image.depth[2 * 9 + 6], 2.0);
/// assert_eq!(image.color[2 * 9 + 6], [1.0; 3]);
/// assert_eq!(image.depth[6 * 9 + 2], f32::INFINITY);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn render_mesh(mesh: &TriangleMesh, camera: &Camera, style: MeshStyle) -> Result<MeshImage> {
    let mut image = MeshImage::new(camera.width as usize, camera.height as usize);
    draw_mesh(mesh, camera, style, &mut image)?;
    Ok(image)
}

/// Draw a mesh into an image that may already hold something.
///
/// Only what is nearer than `image.depth` is drawn, so several meshes, or a
/// mesh and a measured depth image, hide each other correctly. See
/// [`render_mesh`].
///
/// # Errors
///
/// As [`render_mesh`], and [`Error::DimensionMismatch`] if the image does not
/// have the size of the camera. The image is then unchanged.
pub fn draw_mesh(
    mesh: &TriangleMesh,
    camera: &Camera,
    style: MeshStyle,
    image: &mut MeshImage,
) -> Result<()> {
    let pixels = camera.width as usize * camera.height as usize;
    if (image.width, image.height) != (camera.width as usize, camera.height as usize)
        || image.depth.len() != pixels
        || image.color.len() != pixels
    {
        return Err(Error::DimensionMismatch(format!(
            "an image of {} x {} with {} depths and {} colours for a camera of {} x {}",
            image.width,
            image.height,
            image.depth.len(),
            image.color.len(),
            camera.width,
            camera.height
        )));
    }
    draw(mesh, camera, style, &mut image.depth, &mut image.color)
}

/// Render only the depth of a mesh: the distance along the viewing direction,
/// infinite where nothing is drawn.
///
/// # Errors
///
/// As [`render_mesh`].
pub fn render_mesh_depth(mesh: &TriangleMesh, camera: &Camera, faces: Faces) -> Result<Vec<f32>> {
    let mut depth = vec![f32::INFINITY; camera.width as usize * camera.height as usize];
    let style = MeshStyle {
        shading: Shading::White,
        faces,
    };
    draw(mesh, camera, style, &mut depth, &mut [])?;
    Ok(depth)
}

/// Rows a thread draws before it takes the next ones.
const BAND_ROWS: usize = 16;

/// The least work worth a thread, in triangles and in pixels.
const TRIANGLES_PER_THREAD: usize = 4096;
const PIXELS_PER_THREAD: usize = 8192;

/// A vertex in the image.
#[derive(Debug, Clone, Copy)]
struct Corner {
    u: f64,
    v: f64,
    /// `1 / z`, which is linear over the image of a triangle, unlike `z`.
    w: f64,
    color: [f32; 3],
}

/// The part of the triangles that one thread sorted, in their order.
struct Sorted {
    /// Indices of the triangles that touch each band: of faces, or, from
    /// [`CUT`] on, of `cut`.
    bands: Vec<Vec<u32>>,
    /// What is left of triangles that reach behind the near plane.
    cut: Vec<[Corner; 3]>,
}

const CUT: u32 = 1 << 31;

/// Draws into `depth` and, unless it is empty, `color`.
fn draw(
    mesh: &TriangleMesh,
    camera: &Camera,
    style: MeshStyle,
    depth: &mut [f32],
    color: &mut [[f32; 3]],
) -> Result<()> {
    check(mesh, camera)?;
    let (width, height) = (camera.width as usize, camera.height as usize);
    if width == 0 || height == 0 || mesh.faces.is_empty() {
        return Ok(());
    }

    let view = camera.view_matrix.cast::<f64>();
    let near = camera.near as f64;
    let (fx, fy) = (camera.focal_length as f64, camera.fy as f64);
    let (cx, cy) = (camera.cx as f64, camera.cy as f64);
    let colors = mesh
        .colors
        .as_deref()
        .filter(|_| style.shading != Shading::White);
    let project = |p: Point3<f64>, color: [f32; 3]| {
        let w = 1.0 / p.z;
        Corner {
            u: fx * p.x * w + cx,
            v: fy * p.y * w + cy,
            w,
            color,
        }
    };
    let in_camera = |i: usize| Point3::from(view * mesh.vertices[i].cast::<f64>().to_homogeneous());

    // Corners in front of the near plane; `w` is 0 for the others.
    let mut corners = vec![
        Corner {
            u: 0.0,
            v: 0.0,
            w: 0.0,
            color: [1.0; 3],
        };
        mesh.vertices.len()
    ];
    let threads = threads(mesh.vertices.len() / TRIANGLES_PER_THREAD);
    let share = mesh.vertices.len().div_ceil(threads).max(1);
    in_parallel(
        corners.chunks_mut(share).enumerate(),
        threads,
        |(n, part)| {
            for (corner, i) in part.iter_mut().zip(n * share..) {
                let p = in_camera(i);
                let color = colors.map_or([1.0; 3], |c| c[i].into());
                if p.z >= near {
                    *corner = project(p, color);
                } else {
                    corner.color = color;
                }
            }
        },
    );

    // Sort the triangles into bands of rows.
    let band_count = height.div_ceil(BAND_ROWS);
    let sort = |first: usize, faces: &[[usize; 3]]| {
        let mut sorted = Sorted {
            bands: vec![Vec::new(); band_count],
            cut: Vec::new(),
        };
        for (n, face) in faces.iter().enumerate() {
            let triangle = face.map(|i| corners[i]);
            let hidden = triangle.iter().filter(|c| c.w == 0.0).count();
            if hidden == 0 {
                sorted.add(&triangle, (first + n) as u32, width, height);
            } else if hidden < 3 {
                let points = face.map(|i| (in_camera(i), corners[i].color));
                if !points.iter().all(|(p, _)| p.iter().all(|v| v.is_finite())) {
                    continue;
                }
                let (cut, count) = cut_at_near(&points, near);
                let cut = cut.map(|(p, color)| project(p, color));
                for k in 2..count {
                    let triangle = [cut[0], cut[k - 1], cut[k]];
                    sorted.add(&triangle, CUT | sorted.cut.len() as u32, width, height);
                    sorted.cut.push(triangle);
                }
            }
        }
        sorted
    };
    let threads = self::threads(mesh.faces.len() / TRIANGLES_PER_THREAD);
    let share = mesh.faces.len().div_ceil(threads);
    let mut parts: Vec<Option<Sorted>> = Vec::new();
    parts.resize_with(threads, || None);
    let work = parts.iter_mut().zip(mesh.faces.chunks(share)).enumerate();
    in_parallel(work, threads, |(n, (part, faces))| {
        *part = Some(sort(n * share, faces));
    });
    let parts: Vec<Sorted> = parts.into_iter().flatten().collect();

    // Bands are independent, and each draws its triangles in mesh order, so the
    // picture does not depend on the number of threads.
    let band_len = BAND_ROWS * width;
    let mut color_bands = color.chunks_mut(band_len);
    let bands = depth
        .chunks_mut(band_len)
        .enumerate()
        .map(|(band, depth)| (band, depth, color_bands.next().unwrap_or_default()));
    let threads = self::threads(width * height / PIXELS_PER_THREAD);
    in_parallel(bands, threads, |(band, depth, color)| {
        let mut target = Band {
            first_row: band * BAND_ROWS,
            width,
            far: camera.far,
            depth,
            color,
        };
        for part in &parts {
            for &id in &part.bands[band] {
                let triangle = if id < CUT {
                    mesh.faces[id as usize].map(|i| corners[i])
                } else {
                    part.cut[(id - CUT) as usize]
                };
                target.draw(triangle, style);
            }
        }
    });
    Ok(())
}

fn check(mesh: &TriangleMesh, camera: &Camera) -> Result<()> {
    let positive = |v: f32| v > 0.0 && v.is_finite();
    let invalid = |what: String| Err(Error::InvalidInput(what));
    if !positive(camera.focal_length) || !positive(camera.fy) {
        return invalid(format!(
            "focal lengths {} and {} are not positive",
            camera.focal_length, camera.fy
        ));
    }
    if !positive(camera.near) || camera.far.is_nan() || camera.far <= camera.near {
        return invalid(format!(
            "depth range {} to {} is empty or not positive",
            camera.near, camera.far
        ));
    }
    let n = mesh.vertices.len();
    if let Some(face) = mesh.faces.iter().find(|f| f.iter().any(|&i| i >= n)) {
        return invalid(format!("face {face:?} of a mesh with {n} vertices"));
    }
    if mesh.faces.len() >= CUT as usize {
        return invalid(format!("{} faces are too many", mesh.faces.len()));
    }
    match &mesh.colors {
        Some(c) if c.len() != n => invalid(format!("{} colours for {n} vertices", c.len())),
        _ => Ok(()),
    }
}

/// Threads for a job of `parts` parts that are each worth one.
fn threads(parts: usize) -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(parts)
        .max(1)
}

/// Runs `job` on every item, on `threads` threads that each take the next item
/// when they are done with one.
fn in_parallel<T: Send>(
    items: impl Iterator<Item = T> + Send,
    threads: usize,
    job: impl Fn(T) + Sync,
) {
    if threads <= 1 {
        items.for_each(job);
        return;
    }
    let items = Mutex::new(items);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    // Only a panic in `Iterator::next` could poison the lock.
                    let item = items.lock().unwrap_or_else(|e| e.into_inner()).next();
                    let Some(item) = item else { break };
                    job(item);
                }
            });
        }
    });
}

impl Sorted {
    /// Notes `triangle` in the bands it touches.
    fn add(&mut self, triangle: &[Corner; 3], id: u32, width: usize, height: usize) {
        let range = |a: f64, b: f64, c: f64| (a.min(b).min(c), a.max(b).max(c));
        let [a, b, c] = triangle;
        let (left, right) = range(a.u, b.u, c.u);
        let (top, bottom) = range(a.v, b.v, c.v);
        let visible = left < width as f64 && right >= 0.0 && top < height as f64 && bottom >= 0.0;
        if !visible {
            return;
        }
        let first = above(top.max(0.0)) / BAND_ROWS;
        let last = (bottom.min((height - 1) as f64) as usize) / BAND_ROWS;
        for band in self.bands.iter_mut().take(last + 1).skip(first) {
            band.push(id);
        }
    }
}

/// The least whole number that is not below `x >= 0`. (`ceil` is a function call
/// on x86-64 without SSE 4.1.)
#[inline(always)]
fn above(x: f64) -> usize {
    let down = x as usize;
    down + usize::from((down as f64) < x)
}

type Cut = [(Point3<f64>, [f32; 3]); 4];

/// Cuts off the part of a triangle nearer than `near`. Returns the three or
/// four corners of the rest, and how many there are.
fn cut_at_near(triangle: &[(Point3<f64>, [f32; 3]); 3], near: f64) -> (Cut, usize) {
    let mut kept = [(Point3::origin(), [0.0; 3]); 4];
    let mut count = 0;
    let mut keep = |corner| {
        kept[count] = corner;
        count += 1;
    };
    for k in 0..3 {
        let (p, p_color) = triangle[k];
        let (q, q_color) = triangle[(k + 1) % 3];
        if p.z >= near {
            keep((p, p_color));
        }
        if (p.z >= near) != (q.z >= near) {
            let t = (near - p.z) / (q.z - p.z);
            let mut cut = p + (q - p) * t;
            cut.z = near;
            let blend = |a: usize| p_color[a] + (q_color[a] - p_color[a]) * t as f32;
            keep((cut, [blend(0), blend(1), blend(2)]));
        }
    }
    (kept, count)
}

/// `u * x + v * y + c` over the image.
#[derive(Clone, Copy)]
struct Plane {
    u: f64,
    v: f64,
    c: f64,
}

impl Plane {
    /// The sum of three planes with weights.
    fn mix(planes: &[Plane; 3], weights: [f64; 3]) -> Plane {
        let sum = |of: fn(&Plane) -> f64| (0..3).map(|k| of(&planes[k]) * weights[k]).sum::<f64>();
        Plane {
            u: sum(|p| p.u),
            v: sum(|p| p.v),
            c: sum(|p| p.c),
        }
    }

    fn in_row(&self, v: f64) -> f64 {
        self.v * v + self.c
    }
}

/// Some rows of the image.
struct Band<'a> {
    first_row: usize,
    width: usize,
    far: f32,
    depth: &'a mut [f32],
    /// Empty if only the depth is wanted.
    color: &'a mut [[f32; 3]],
}

impl Band<'_> {
    fn draw(&mut self, [a, b, c]: [Corner; 3], style: MeshStyle) {
        // Negative where the corners run counterclockwise in the image, whose v
        // axis points down.
        let area = (b.u - a.u) * (c.v - a.v) - (b.v - a.v) * (c.u - a.u);
        let wanted = match style.faces {
            Faces::Both => area != 0.0,
            Faces::Front => area < 0.0,
            Faces::Back => area > 0.0,
        };
        if !wanted || !area.is_finite() {
            return;
        }

        // 0 on the edge from p to q, and `area` at the third corner. The two
        // triangles at an edge get exactly opposite planes, whatever is lost to
        // rounding, so they leave no gap between them.
        let edge = |p: &Corner, q: &Corner| Plane {
            u: p.v - q.v,
            v: q.u - p.u,
            c: p.u * q.v - q.u * p.v,
        };
        let edges = [edge(&b, &c), edge(&c, &a), edge(&a, &b)];
        // The weight of each corner: 1 there and 0 on the opposite edge.
        let weights = edges.map(|e| Plane {
            u: e.u / area,
            v: e.v / area,
            c: e.c / area,
        });
        let w = Plane::mix(&weights, [a.w, b.w, c.w]);

        let rows = self.depth.len() / self.width;
        let first = above(a.v.min(b.v).min(c.v).max(self.first_row as f64));
        let last = a.v.max(b.v).max(c.v);
        for row in first..self.first_row + rows {
            let v = row as f64;
            if v > last {
                break;
            }
            // Where no weight is negative.
            let (mut from, mut to) = (0.0f64, self.width as f64 - 1.0);
            for edge in &edges {
                let at = edge.in_row(v);
                let crossing = -at / edge.u;
                if edge.u == 0.0 {
                    if at * area < 0.0 {
                        to = -1.0;
                    }
                } else if (edge.u > 0.0) == (area > 0.0) {
                    from = from.max(crossing);
                } else {
                    to = to.min(crossing);
                }
            }
            if to < from {
                continue;
            }
            let (from, to) = (above(from), to as usize + 1);
            if from >= to {
                continue;
            }

            let at = (row - self.first_row) * self.width;
            let depth = &mut self.depth[at..][from..to];
            let far = self.far;
            let w_row = w.in_row(v);
            let z = |i: usize| (1.0 / (w.u * (from + i) as f64 + w_row)) as f32;
            if self.color.is_empty() {
                for (i, old) in depth.iter_mut().enumerate() {
                    let z = z(i);
                    *old = if z < *old && z < far { z } else { *old };
                }
                continue;
            }
            let color = &mut self.color[at..][from..to];
            if style.shading != Shading::Smooth {
                for (i, (old, pixel)) in depth.iter_mut().zip(color).enumerate() {
                    let z = z(i);
                    if z < *old && z < far {
                        *old = z;
                        *pixel = a.color;
                    }
                }
                continue;
            }
            // color / z is linear over the image, like 1 / z.
            let channels: [Plane; 3] = std::array::from_fn(|k| {
                let of = |p: &Corner| p.w * p.color[k] as f64;
                Plane::mix(&weights, [of(&a), of(&b), of(&c)])
            });
            for (i, (old, pixel)) in depth.iter_mut().zip(color).enumerate() {
                let z = z(i);
                if z < *old && z < far {
                    *old = z;
                    let u = (from + i) as f64;
                    *pixel = channels.map(|c| (c.u * u + c.in_row(v)) as f32 * z);
                }
            }
        }
    }
}
