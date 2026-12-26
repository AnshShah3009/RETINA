//! A triangle mesh from splats.
//!
//! The splats are rendered to depth images from known cameras, which a TSDF
//! volume ([`cv_3d::TSDFVolume`]) merges into one surface. This is the way of
//! Huang et al., *2D Gaussian Splatting for Geometrically Accurate Radiance
//! Fields* (2024), §5: every camera votes, so what only one of them sees wrongly
//! averages out.

use std::collections::HashMap;

use cv_3d::TSDFVolume;
use cv_3d::tsdf::Triangle;
use cv_core::{CameraIntrinsicsF32, Error, Result, TriangleMesh};
use cv_hal::DeviceId;
use cv_runtime::orchestrator::RuntimeRunner;
use nalgebra::{Matrix4, Point3, Vector3};
use rayon::prelude::*;

use super::rasterize::{Camera, GaussianRasterizer, TILE};
use super::types::GaussianCloud;

/// Largest depth in the units of the volume. [`TSDFVolume`] is made for rooms
/// in metres, and a reconstruction from photographs has any unit.
const VOLUME_DEPTH: f32 = 8.0;

/// Settings of [`mesh_from_splats`]. Lengths are in the units of the splats.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplatMeshOptions {
    /// Side of a voxel: details smaller than this are lost.
    pub voxel_size: f32,
    /// How far from a surface a depth image still counts; 3 voxels by default.
    /// Less leaves holes, more moves curved surfaces towards the cameras.
    pub truncation: f32,
    /// Ignore surfaces farther than this from a camera; no limit by default.
    /// Photographs of the outdoors need one: a distant background fills a large
    /// volume, and surfaces nearer than 1/800 of the farthest are lost.
    pub max_depth: f32,
    /// Leave out connected parts with fewer triangles than this, which are
    /// mostly stray splats; 50 by default.
    pub min_part: usize,
    /// See [`GaussianRasterizer::footprint_blur`]; 0.3 by default, as in training.
    pub footprint_blur: f32,
}

impl SplatMeshOptions {
    /// The defaults for this voxel size.
    pub fn new(voxel_size: f32) -> Self {
        Self {
            voxel_size,
            truncation: 3.0 * voxel_size,
            max_depth: f32::INFINITY,
            min_part: 50,
            footprint_blur: 0.3,
        }
    }
}

/// Mesh the surface that `cameras` see in a trained cloud, with vertex normals
/// and colours.
///
/// The cameras of the training photographs are the natural choice: the splats
/// say little about what none of them saw. Vertices are shared between
/// triangles. The mesh is empty if nothing solid is in view.
///
/// # Errors
/// If `voxel_size`, `truncation` or `max_depth` is not a positive number, or
/// `footprint_blur` is negative.
///
/// # Example
/// ```
/// use cv_rendering::gaussian_splatting::{
///     Camera, Gaussian, GaussianCloud, SplatMeshOptions, mesh_from_splats,
/// };
/// use nalgebra::{Point3, Vector3, Vector4};
///
/// // A flat, opaque splat two units in front of the camera.
/// let upright = Vector4::new(0.0, 0.0, 0.0, 1.0);
/// let disc = Gaussian::new(
///     Point3::new(0.0, 0.0, 2.0),
///     Vector3::new(0.3, 0.3, 0.001),
///     upright,
///     Vector3::new(1.0, 0.0, 0.0),
/// );
/// let cloud = GaussianCloud::from_gaussians(vec![disc.with_opacity(0.95)]);
/// let camera = Camera::new(Point3::origin(), upright, 80.0, 64, 64);
/// let mesh = mesh_from_splats(&cloud, &[camera], &SplatMeshOptions::new(0.05))?;
/// assert!(mesh.num_faces() > 50);
/// assert!(mesh.vertices.iter().all(|v| (v.z - 2.0).abs() < 0.01));
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn mesh_from_splats(
    cloud: &GaussianCloud,
    cameras: &[Camera],
    options: &SplatMeshOptions,
) -> Result<TriangleMesh> {
    for (name, value) in [
        ("voxel_size", options.voxel_size),
        ("truncation", options.truncation),
    ] {
        if !(value > 0.0 && value.is_finite()) {
            return Err(Error::InvalidInput(format!(
                "{name} is {value}, not a positive number"
            )));
        }
    }
    if options.max_depth.is_nan() || options.max_depth <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "max_depth is {}, not a positive number",
            options.max_depth
        )));
    }

    if !(options.footprint_blur >= 0.0 && options.footprint_blur.is_finite()) {
        return Err(Error::InvalidInput(format!(
            "footprint_blur is {}, not a number from 0 up",
            options.footprint_blur
        )));
    }

    // Two passes over the cameras. Keeping the frames of the first would take 7
    // bytes per pixel, gigabytes for the photographs of a normal scene.
    let rasterizer = |camera: &Camera| {
        GaussianRasterizer::new(camera.clone(), TILE, TILE)
            .with_footprint_blur(options.footprint_blur)
    };
    let farthest = cameras
        .iter()
        .flat_map(|camera| rasterizer(camera).render_surface_depth(cloud))
        .filter(|&d| d <= options.max_depth)
        .fold(0.0f32, f32::max);
    if farthest == 0.0 {
        return Ok(TriangleMesh::new());
    }
    let unit = farthest / VOLUME_DEPTH;

    let mut volume = TSDFVolume::new(options.voxel_size / unit, options.truncation / unit)
        .with_depth_scale(unit);
    // The volume runs on the calling thread's pool. Asking the runtime for a
    // runner would start the GPU, which this does not use.
    let runner = RuntimeRunner::Sync(DeviceId(0));
    for camera in cameras {
        let frame = Frame::render(cloud, &rasterizer(camera), options.max_depth);
        volume.integrate_ctx(
            &frame.depth,
            Some(&frame.color),
            &intrinsics(camera),
            &camera_to_volume(camera, unit),
            camera.width as usize,
            camera.height as usize,
            &runner,
        )?;
    }

    let mesh = weld(&volume.extract_mesh(), 1e-3 * options.voxel_size / unit);
    let mut mesh = without_small_parts(mesh, options.min_part);
    for v in &mut mesh.vertices {
        *v *= unit;
    }
    mesh.compute_vertex_normals();
    Ok(mesh)
}

/// What one camera sees: 0 in `depth` is nothing.
struct Frame {
    depth: Vec<f32>,
    color: Vec<Vector3<u8>>,
}

impl Frame {
    fn render(cloud: &GaussianCloud, rasterizer: &GaussianRasterizer, max_depth: f32) -> Self {
        let (mut depth, image) = rasterizer.render_surface(cloud);
        for d in depth.iter_mut().filter(|d| **d > max_depth) {
            *d = 0.0;
        }
        let color = image
            .color
            .iter()
            .zip(&image.alpha)
            // Without the share of the black background.
            .map(|(c, &alpha)| c.map(|v| (v / alpha.max(1e-3) * 255.0).round() as u8))
            .collect();
        Self { depth, color }
    }
}

fn intrinsics(camera: &Camera) -> CameraIntrinsicsF32 {
    CameraIntrinsicsF32::new(
        camera.focal_length,
        camera.fy,
        camera.cx,
        camera.cy,
        camera.width,
        camera.height,
    )
}

/// The pose of the camera in a volume whose unit is `unit` scene units long.
fn camera_to_volume(camera: &Camera, unit: f32) -> Matrix4<f32> {
    let rotation = camera.view_matrix.fixed_view::<3, 3>(0, 0).transpose();
    let mut pose = Matrix4::identity();
    pose.fixed_view_mut::<3, 3>(0, 0).copy_from(&rotation);
    let center = camera.center().coords / unit;
    pose.fixed_view_mut::<3, 1>(0, 3).copy_from(&center);
    pose
}

/// Joins the separate triangles of the volume at vertices closer than
/// `tolerance`, which are the same but for rounding. Triangles that shrink to a
/// line are dropped.
fn weld(triangles: &[Triangle], tolerance: f32) -> TriangleMesh {
    let cell_size = 8.0 * tolerance;
    let cell = |p: Point3<f32>| p.coords.map(|c| (c / cell_size).floor() as i64);
    let mut grid: HashMap<Vector3<i64>, Vec<usize>> = HashMap::new();
    let mut vertices: Vec<Point3<f32>> = Vec::new();
    let mut colors: Vec<Point3<f32>> = Vec::new();
    let mut index_of = |p: Point3<f32>, color: Vector3<u8>| -> usize {
        let reach = Vector3::repeat(tolerance);
        let (low, high) = (cell(p - reach), cell(p + reach));
        for x in low.x..=high.x {
            for y in low.y..=high.y {
                for z in low.z..=high.z {
                    let near = grid.get(&Vector3::new(x, y, z)).into_iter().flatten();
                    for &i in near {
                        if (vertices[i] - p).norm() <= tolerance {
                            return i;
                        }
                    }
                }
            }
        }
        grid.entry(cell(p)).or_default().push(vertices.len());
        vertices.push(p);
        colors.push(Point3::from(color.map(|c| f32::from(c) / 255.0)));
        vertices.len() - 1
    };
    let faces = triangles
        .iter()
        .map(|t| std::array::from_fn(|k| index_of(t.vertices[k], t.colors[k])))
        .filter(|&[a, b, c]: &[usize; 3]| a != b && b != c && c != a)
        .collect();
    let mut mesh = TriangleMesh::with_vertices_and_faces(vertices, faces);
    mesh.colors = Some(colors);
    mesh
}

/// Drops the connected parts with fewer than `min_faces` triangles, and the
/// vertices that no triangle uses.
fn without_small_parts(mesh: TriangleMesh, min_faces: usize) -> TriangleMesh {
    // Union-find over the vertices; the root of a part is its first vertex.
    let mut parent: Vec<usize> = (0..mesh.vertices.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for &[a, b, c] in &mesh.faces {
        for other in [b, c] {
            let (p, q) = (root(&mut parent, a), root(&mut parent, other));
            parent[p.max(q)] = p.min(q);
        }
    }
    let mut size = vec![0usize; parent.len()];
    for face in &mesh.faces {
        size[root(&mut parent, face[0])] += 1;
    }

    let mut new_index = vec![usize::MAX; parent.len()];
    let mut kept = Vec::new();
    let mut faces = Vec::new();
    for face in &mesh.faces {
        if size[root(&mut parent, face[0])] < min_faces {
            continue;
        }
        faces.push(face.map(|i| {
            if new_index[i] == usize::MAX {
                new_index[i] = kept.len();
                kept.push(i);
            }
            new_index[i]
        }));
    }
    let vertices = kept.par_iter().map(|&i| mesh.vertices[i]).collect();
    let mut out = TriangleMesh::with_vertices_and_faces(vertices, faces);
    out.colors = mesh
        .colors
        .map(|colors| kept.iter().map(|&i| colors[i]).collect());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triangle(corners: [[f32; 3]; 3]) -> Triangle {
        Triangle {
            vertices: corners.map(Point3::from),
            normals: [Vector3::z(); 3],
            colors: [Vector3::new(255, 0, 0); 3],
        }
    }

    #[test]
    fn welding_shares_vertices_and_small_parts_go() {
        let nudge = 1.0 + 1e-6;
        let triangles = [
            // A square of two triangles whose shared corners differ by rounding...
            triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            triangle([[nudge, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, nudge, 0.0]]),
            // ...one that is only a line, and one on its own.
            triangle([[0.0, 0.0, 0.0], [1e-6, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            triangle([[5.0, 0.0, 0.0], [6.0, 0.0, 0.0], [5.0, 1.0, 0.0]]),
        ];
        let mesh = weld(&triangles, 1e-4);
        assert_eq!((mesh.num_vertices(), mesh.num_faces()), (7, 3));
        assert_eq!(mesh.faces[1], [1, 3, 2]);

        let mesh = without_small_parts(mesh, 2);
        assert_eq!((mesh.num_vertices(), mesh.num_faces()), (4, 2));
        assert_eq!(mesh.colors.unwrap().len(), 4);
    }
}
