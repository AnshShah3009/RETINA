//! 3D Visualization
//!
//! This module provides 3D plotting capabilities for point clouds and 3D data,
//! similar to plotly's 3D scatter plots.
//!
//! ## Quick Start
//!
//! ```no_run
//! use cv_plot::three_d::{PointCloud3D, Plot3D};
//!
//! // Create a point cloud from (x, y, z) coordinates
//! let mut pc = PointCloud3D::new("My Point Cloud");
//! pc.add_points(&[0.0, 1.0, 2.0], &[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0]);
//!
//! // Create and save a 3D plot
//! let plot = Plot3D::new()
//!     .add_point_cloud(pc)
//!     .title("3D Point Cloud");
//! // `no_run`: this example writes a file, and doctests execute with the
//! // crate root as the working directory, so running it during `cargo test`
//! // deposited `pointcloud.html` into the source tree. That is how a 3 KB
//! // generated artifact ended up committed. `no_run` still type-checks the
//! // example, which is the part worth testing.
//! plot.save_html("pointcloud.html").unwrap();
//! ```

use crate::PlotError;
use crate::export::{escape_markup, is_singular};
use crate::style::Color;
use std::io::Write;

/// A 3D point with position, normal, color and size
#[derive(Debug, Clone)]
pub struct Point3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub nx: Option<f64>,
    pub ny: Option<f64>,
    pub nz: Option<f64>,
    pub color: Color,
    pub size: f64,
}

impl Point3D {
    /// Create a new 3D point
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self {
            x,
            y,
            z,
            nx: None,
            ny: None,
            nz: None,
            color: Color::blue(),
            size: 3.0,
        }
    }

    /// Create a 3D point with normal
    pub fn with_normal(x: f64, y: f64, z: f64, nx: f64, ny: f64, nz: f64) -> Self {
        Self {
            x,
            y,
            z,
            nx: Some(nx),
            ny: Some(ny),
            nz: Some(nz),
            color: Color::blue(),
            size: 3.0,
        }
    }

    /// Create a colored 3D point
    pub fn with_color(x: f64, y: f64, z: f64, color: Color) -> Self {
        Self {
            x,
            y,
            z,
            nx: None,
            ny: None,
            nz: None,
            color,
            size: 3.0,
        }
    }

    /// Create a colored 3D point with normal
    pub fn with_all(x: f64, y: f64, z: f64, nx: f64, ny: f64, nz: f64, color: Color) -> Self {
        Self {
            x,
            y,
            z,
            nx: Some(nx),
            ny: Some(ny),
            nz: Some(nz),
            color,
            size: 3.0,
        }
    }

    /// Whether the point has a position that can be drawn. WebGL holds
    /// positions as 32-bit floats, so a value beyond their range has none.
    fn is_drawable(&self) -> bool {
        [self.x, self.y, self.z]
            .iter()
            .all(|&v| (v as f32).is_finite())
    }

    /// Set point size
    pub fn with_size(mut self, size: f64) -> Self {
        self.size = size;
        self
    }
}

/// A 3D point cloud
#[derive(Debug, Clone)]
pub struct PointCloud3D {
    pub name: String,
    pub points: Vec<Point3D>,
    pub color: Color,
}

impl PointCloud3D {
    /// Create a new empty point cloud
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            points: Vec::new(),
            color: Color::blue(),
        }
    }

    /// Add points from separate x, y, z arrays
    pub fn add_points(&mut self, x: &[f64], y: &[f64], z: &[f64]) -> &mut Self {
        for i in 0..x.len().min(y.len()).min(z.len()) {
            self.add_point(x[i], y[i], z[i]);
        }
        self
    }

    /// Add points with normals from separate x, y, z, nx, ny, nz arrays
    pub fn add_points_with_normals(
        &mut self,
        x: &[f64],
        y: &[f64],
        z: &[f64],
        nx: &[f64],
        ny: &[f64],
        nz: &[f64],
    ) -> &mut Self {
        let n = x
            .len()
            .min(y.len())
            .min(z.len())
            .min(nx.len())
            .min(ny.len())
            .min(nz.len());
        for i in 0..n {
            self.points.push(Point3D::with_all(
                x[i], y[i], z[i], nx[i], ny[i], nz[i], self.color,
            ));
        }
        self
    }

    /// Add colored points with normals
    #[allow(clippy::too_many_arguments)]
    pub fn add_points_with_all(
        &mut self,
        x: &[f64],
        y: &[f64],
        z: &[f64],
        nx: &[f64],
        ny: &[f64],
        nz: &[f64],
        colors: &[Color],
    ) -> &mut Self {
        let n = x
            .len()
            .min(y.len())
            .min(z.len())
            .min(nx.len())
            .min(ny.len())
            .min(nz.len())
            .min(colors.len());
        for i in 0..n {
            self.points.push(Point3D::with_all(
                x[i], y[i], z[i], nx[i], ny[i], nz[i], colors[i],
            ));
        }
        self
    }

    /// Add a single point
    pub fn add_point(&mut self, x: f64, y: f64, z: f64) -> &mut Self {
        self.points.push(Point3D::with_color(x, y, z, self.color));
        self
    }

    /// Add colored points
    pub fn add_colored_points(
        &mut self,
        x: &[f64],
        y: &[f64],
        z: &[f64],
        colors: &[Color],
    ) -> &mut Self {
        for i in 0..x.len().min(y.len()).min(z.len()).min(colors.len()) {
            self.points
                .push(Point3D::with_color(x[i], y[i], z[i], colors[i]));
        }
        self
    }

    /// Colorize points by depth (z-coordinate)
    pub fn colorize_by_depth(&mut self) -> &mut Self {
        let depths = || self.drawable().map(|p| p.z);
        let min_z = depths().fold(f64::INFINITY, f64::min);
        let max_z = depths().fold(f64::NEG_INFINITY, f64::max);
        let range = max_z - min_z;

        for point in &mut self.points {
            let t = if range > 0.0 {
                (point.z - min_z) / range
            } else {
                0.5
            };
            point.color = Color::from_depth(t);
        }
        self
    }

    /// Set the color of the points so far and the default for those added later
    pub fn color(mut self, color: Color) -> Self {
        self.color = color;
        for point in &mut self.points {
            point.color = color;
        }
        self
    }

    /// The points that can be drawn
    fn drawable(&self) -> impl Iterator<Item = &Point3D> {
        self.points.iter().filter(|p| p.is_drawable())
    }

    /// Get bounding box as `(min_x, max_x, min_y, max_y, min_z, max_z)`
    ///
    /// Points without a usable position (a NaN, an infinity, or a value beyond
    /// the range of `f32`) are left out, as they are when plotting. Without any
    /// other point this is the unit cube.
    pub fn bounding_box(&self) -> (f64, f64, f64, f64, f64, f64) {
        bounding_box(self.drawable()).unwrap_or((0.0, 1.0, 0.0, 1.0, 0.0, 1.0))
    }
}

type Box3 = (f64, f64, f64, f64, f64, f64);

/// Bounding box of `points`, or `None` if there are none.
fn bounding_box<'a>(points: impl Iterator<Item = &'a Point3D>) -> Option<Box3> {
    points.fold(None, |bounds, p| {
        let (x0, x1, y0, y1, z0, z1) = bounds.unwrap_or((p.x, p.x, p.y, p.y, p.z, p.z));
        Some((
            x0.min(p.x),
            x1.max(p.x),
            y0.min(p.y),
            y1.max(p.y),
            z0.min(p.z),
            z1.max(p.z),
        ))
    })
}

/// The cube around the data that a view shows.
#[derive(Debug, Clone, Copy)]
struct ViewCube {
    center: [f64; 3],
    half: f64,
}

impl ViewCube {
    /// Lower end along one axis.
    fn lo(&self, axis: usize) -> f64 {
        self.center[axis] - self.half
    }

    /// Upper end along one axis.
    fn hi(&self, axis: usize) -> f64 {
        self.center[axis] + self.half
    }

    /// Where the drawn axes meet: at the origin, or at the lower side of the
    /// cube in each direction in which the origin is outside.
    fn origin(&self) -> [f64; 3] {
        std::array::from_fn(|i| {
            if self.lo(i) <= 0.0 && 0.0 < self.hi(i) {
                0.0
            } else {
                self.lo(i)
            }
        })
    }
}

/// 3D plot configuration
#[derive(Debug, Clone)]
pub struct Plot3D {
    point_clouds: Vec<PointCloud3D>,
    title: String,
    width: f64,
    height: f64,
    camera_angle: (f64, f64),
    show_axes: bool,
    show_grid: bool,
    point_size: f64,
}

impl Default for Plot3D {
    fn default() -> Self {
        Self::new()
    }
}

impl Plot3D {
    /// Create a new 3D plot
    pub fn new() -> Self {
        Self {
            point_clouds: Vec::new(),
            title: "3D Plot".to_string(),
            width: 800.0,
            height: 600.0,
            camera_angle: (30.0, 45.0),
            show_axes: true,
            show_grid: true,
            point_size: 3.0,
        }
    }

    /// Add a point cloud
    pub fn add_point_cloud(mut self, point_cloud: PointCloud3D) -> Self {
        self.point_clouds.push(point_cloud);
        self
    }

    /// Set plot title
    pub fn title(mut self, title: &str) -> Self {
        self.title = title.to_string();
        self
    }

    /// Set plot size
    pub fn size(mut self, width: f64, height: f64) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Set camera angle (elevation, azimuth in degrees)
    pub fn camera_angle(mut self, elevation: f64, azimuth: f64) -> Self {
        self.camera_angle = (elevation, azimuth);
        self
    }

    /// Show/hide axes
    pub fn axes(mut self, show: bool) -> Self {
        self.show_axes = show;
        self
    }

    /// Show/hide grid
    pub fn grid(mut self, show: bool) -> Self {
        self.show_grid = show;
        self
    }

    /// Set default point size
    ///
    /// This is the size the interactive HTML viewer draws every point at.
    /// [`Plot3D::to_svg`] cannot honour it: an SVG point is drawn at its own
    /// [`Point3D::size`], because a point that was never sized explicitly is
    /// indistinguishable from one sized to exactly the constructor default.
    /// Use `Point3D::with_size` for a specific radius in the SVG.
    pub fn point_size(mut self, size: f64) -> Self {
        self.point_size = size;
        self
    }

    /// Convert 3D point to 2D screen coordinates using simple orthographic projection
    fn project(&self, x: f64, y: f64, z: f64) -> (f64, f64) {
        let (elev, azim) = self.camera_angle;
        let elev_rad = elev.to_radians();
        let azim_rad = azim.to_radians();

        let cos_elev = elev_rad.cos();
        let sin_elev = elev_rad.sin();
        let cos_azim = azim_rad.cos();
        let sin_azim = azim_rad.sin();

        let x_proj = x * cos_azim - z * sin_azim;
        let y_proj = y * cos_elev - (x * sin_azim + z * cos_azim) * sin_elev;

        (x_proj, y_proj)
    }

    /// Reject a plot that cannot be drawn, before any file is created.
    ///
    /// `to_svg` and `to_html` return a `String` and cannot report anything. A
    /// plot without points, or with a size, an angle or a point size that is
    /// not usable, would give a blank or an invalid file.
    fn ensure_plottable(&self) -> Result<(), PlotError> {
        let invalid = |problem: String| Err(PlotError::InvalidData(problem));
        let usable = |v: f64| v.is_finite() && v > 0.0;
        if !usable(self.width) || !usable(self.height) {
            return invalid(format!(
                "plot size {}x{} is not a usable canvas: width and height must be finite and positive",
                self.width, self.height
            ));
        }
        let (elevation, azimuth) = self.camera_angle;
        if !elevation.is_finite() || !azimuth.is_finite() {
            return invalid(format!(
                "the camera angle ({elevation}, {azimuth}) is not finite"
            ));
        }
        if !usable(self.point_size) {
            return invalid(format!(
                "the point size {} is not positive",
                self.point_size
            ));
        }
        let mut points = self.drawable().peekable();
        if points.peek().is_none() {
            return invalid("3D plot contains no points to plot".to_string());
        }
        if points.any(|p| !p.size.is_finite() || p.size < 0.0) {
            return invalid("a point has a negative or infinite size".to_string());
        }
        Ok(())
    }

    /// The points of all clouds that can be drawn
    fn drawable(&self) -> impl Iterator<Item = &Point3D> {
        self.point_clouds.iter().flat_map(PointCloud3D::drawable)
    }

    /// The cube around all data. One point has no size, nor have several that
    /// are equal up to rounding; they are shown in the middle of a unit cube, as
    /// is a plot without any.
    fn view_cube(&self) -> ViewCube {
        let (x0, x1, y0, y1, z0, z1) =
            bounding_box(self.drawable()).unwrap_or((0.0, 1.0, 0.0, 1.0, 0.0, 1.0));
        let span = (x1 - x0).max(y1 - y0).max(z1 - z0);
        let largest = [x0, x1, y0, y1, z0, z1]
            .iter()
            .fold(0.0, |a: f64, v| a.max(v.abs()));
        ViewCube {
            center: [(x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0],
            half: if is_singular(span, largest) {
                0.5
            } else {
                span / 2.0
            },
        }
    }

    /// Camera position for the Three.js viewer, relative to the centre of the
    /// data and derived from `camera_angle`.
    ///
    /// The viewer is user-rotatable by dragging, so the camera placement only
    /// sets the initial viewpoint. It follows the same convention as `project`:
    /// azimuth rotates the x/z axes, elevation lifts the eye above the
    /// x/z plane, and the distance is scaled from the data.
    fn camera_position(&self) -> (f64, f64, f64) {
        let (elev, azim) = self.camera_angle;
        let elev_rad = elev.to_radians();
        let azim_rad = azim.to_radians();

        // The eye sits along the view axis of `project`: the cross product of
        // its screen axes x = (cos a, 0, -sin a) and y = (-sin a sin e, cos e,
        // -cos a sin e) is (sin a cos e, sin e, cos a cos e), y up. This used
        // to treat z as up and elevation as a polar angle, so at elevation 0,
        // azimuth 90 the HTML opened looking down +z while the SVG looked
        // along x, and at the default (30, 45) the two views were ~22 deg apart.
        let distance = self.view_cube().half * 5.0;
        (
            distance * elev_rad.cos() * azim_rad.sin(),
            distance * elev_rad.sin(),
            distance * elev_rad.cos() * azim_rad.cos(),
        )
    }

    /// Generate HTML with 3D visualization using Three.js
    pub fn to_html(&self) -> String {
        let mut js_points = String::new();
        let mut js_colors = String::new();

        for point in self.drawable() {
            js_points.push_str(&format!("{{x:{},y:{},z:{}}},", point.x, point.y, point.z));
            let c = &point.color;
            js_colors.push_str(&format!("[{},{},{}],", c.0, c.1, c.2));
        }

        let view = self.view_cube();
        let [center_x, center_y, center_z] = view.center;
        let (cam_x, cam_y, cam_z) = self.camera_position();
        // The data turns about its centre, 5 half sizes away.
        let (near, far) = (view.half / 10.0, view.half * 100.0);
        let origin = view.origin();
        let [axes_x, axes_y, axes_z]: [f64; 3] =
            std::array::from_fn(|i| origin[i] - view.center[i]);
        // `show_axes` gates the SVG axes; keep the helper in step with it.
        let axes_size = if self.show_axes { 4.0 * view.half } else { 0.0 };

        format!(
            r#"<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>{title}</title>
    <style>
        body {{ margin: 0; overflow: hidden; }}
        #container {{ width: {width}px; height: {height}px; }}
    </style>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
</head>
<body>
    <div id="container"></div>
    <script>
        const container = document.getElementById('container');
        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x1a1a2e);
        
        const camera = new THREE.PerspectiveCamera(75, {width}/{height}, {near}, {far});
        camera.position.set({cam_x}, {cam_y}, {cam_z});
        camera.lookAt(0, 0, 0);
        
        const renderer = new THREE.WebGLRenderer({{antialias: true}});
        renderer.setSize({width}, {height});
        container.appendChild(renderer.domElement);
        
        const points = [{js_points}];
        const colors = [{js_colors}];
        
        // Positions are 32-bit floats, so they are stored relative to the centre
        // of the data. It is also the point the camera looks at and the data
        // turns about.
        const center = new THREE.Vector3({center_x}, {center_y}, {center_z});
        
        const geometry = new THREE.BufferGeometry();
        const positions = new Float32Array(points.length * 3);
        const colorArray = new Float32Array(points.length * 3);
        
        for (let i = 0; i < points.length; i++) {{
            positions[i * 3] = points[i].x - center.x;
            positions[i * 3 + 1] = points[i].y - center.y;
            positions[i * 3 + 2] = points[i].z - center.z;
            colorArray[i * 3] = colors[i][0] / 255;
            colorArray[i * 3 + 1] = colors[i][1] / 255;
            colorArray[i * 3 + 2] = colors[i][2] / 255;
        }}
        
        geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        geometry.setAttribute('color', new THREE.BufferAttribute(colorArray, 3));
        
        const material = new THREE.PointsMaterial({{size: {point_size}, sizeAttenuation: false, vertexColors: true}});
        const pointCloud = new THREE.Points(geometry, material);
        scene.add(pointCloud);
        
        const axesHelper = new THREE.AxesHelper({axes_size});
        axesHelper.position.set({axes_x}, {axes_y}, {axes_z});
        // Part of the cloud, so that the axes turn with it.
        pointCloud.add(axesHelper);
        
        let isDragging = false;
        let previousMousePosition = {{x: 0, y: 0}};
        
        container.addEventListener('mousedown', (e) => {{
            isDragging = true;
            previousMousePosition = {{x: e.clientX, y: e.clientY}};
        }});
        
        container.addEventListener('mouseup', () => isDragging = false);
        container.addEventListener('mouseleave', () => isDragging = false);
        
        container.addEventListener('mousemove', (e) => {{
            if (!isDragging) return;
            const deltaX = e.clientX - previousMousePosition.x;
            const deltaY = e.clientY - previousMousePosition.y;
            pointCloud.rotation.y += deltaX * 0.01;
            pointCloud.rotation.x += deltaY * 0.01;
            previousMousePosition = {{x: e.clientX, y: e.clientY}};
        }});
        
        function animate() {{
            requestAnimationFrame(animate);
            renderer.render(scene, camera);
        }}
        animate();
    </script>
</body>
</html>"#,
            title = escape_markup(&self.title),
            width = self.width,
            height = self.height,
            js_points = js_points,
            js_colors = js_colors,
            point_size = self.point_size,
            cam_x = cam_x,
            cam_y = cam_y,
            cam_z = cam_z,
        )
    }

    /// Save 3D plot as interactive HTML
    pub fn save_html(&self, path: &str) -> Result<(), PlotError> {
        self.ensure_plottable()?;
        let html = self.to_html();
        let mut file = std::fs::File::create(path)?;
        file.write_all(html.as_bytes())?;
        Ok(())
    }

    /// Generate SVG (simple 2D projection)
    pub fn to_svg(&self) -> String {
        if self.point_clouds.is_empty() {
            return String::new();
        }

        // Fit the projection of the cube around the data into the canvas.
        let view = self.view_cube();
        let (mut half_x, mut half_y) = (0.0f64, 0.0f64);
        for corner in 0..8 {
            let [x, y, z] = std::array::from_fn(|i| if corner >> i & 1 == 0 { -1.0 } else { 1.0 });
            let (px, py) = self.project(x, y, z);
            half_x = half_x.max(px);
            half_y = half_y.max(py);
        }
        let scale = (self.width.min(self.height) * 0.4) / half_x.max(half_y) / view.half;
        // The centre is taken off first: far from the origin, the rounding of a
        // projected position can be larger than the cloud.
        let to_canvas = |p: [f64; 3]| {
            let [x, y, z] = std::array::from_fn(|i| p[i] - view.center[i]);
            let (px, py) = self.project(x, y, z);
            (
                self.width / 2.0 + px * scale,
                self.height / 2.0 - py * scale,
            )
        };

        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\">\n  <rect width=\"100%\" height=\"100%\" fill=\"#1a1a2e\"/>\n  <text x=\"{:.0}\" y=\"30\" fill=\"white\" font-size=\"16\" text-anchor=\"middle\">{}</text>\n",
            self.width,
            self.height,
            self.width,
            self.height,
            self.width / 2.0,
            escape_markup(&self.title)
        );

        if self.show_grid {
            // The x/y side of the cube, drawn through the same view rotation as
            // the points.
            let steps = 4;
            for i in 0..=steps {
                let t = i as f64 / steps as f64;
                let at = |axis: usize| view.lo(axis) + t * 2.0 * view.half;
                let z = view.lo(2);
                for (from, to) in [
                    ([at(0), view.lo(1), z], [at(0), view.hi(1), z]),
                    ([view.lo(0), at(1), z], [view.hi(0), at(1), z]),
                ] {
                    let ((x1, y1), (x2, y2)) = (to_canvas(from), to_canvas(to));
                    svg.push_str(&format!(
                        r##"  <line x1="{x1:.1}" y1="{y1:.1}" x2="{x2:.1}" y2="{y2:.1}" stroke="#3a3a5e" stroke-width="0.5"/>
"##
                    ));
                }
            }
        }

        if self.show_axes {
            let origin = view.origin();
            let (x1, y1) = to_canvas(origin);
            for (axis, (name, color)) in [("X", "red"), ("Y", "green"), ("Z", "blue")]
                .into_iter()
                .enumerate()
            {
                let mut end = origin;
                end[axis] = view.hi(axis);
                let (x2, y2) = to_canvas(end);
                let label_x = x2 + 10.0;
                svg.push_str(&format!(
                    r#"  <line x1="{x1:.1}" y1="{y1:.1}" x2="{x2:.1}" y2="{y2:.1}" stroke="{color}" stroke-width="2"/>
  <text x="{label_x:.1}" y="{y2:.1}" fill="{color}" font-size="12">{name}</text>
"#
                ));
            }
        }

        for point in self.drawable() {
            let (x, y) = to_canvas([point.x, point.y, point.z]);
            svg.push_str(&format!(
                r#"  <circle cx="{x:.1}" cy="{y:.1}" r="{:.1}" fill="rgb({},{},{})" opacity="0.8"/>
"#,
                point.size, point.color.0, point.color.1, point.color.2
            ));
        }

        svg.push_str("</svg>");
        svg
    }

    /// Save as SVG file
    pub fn save_svg(&self, path: &str) -> Result<(), PlotError> {
        self.ensure_plottable()?;
        let svg = self.to_svg();
        let mut file = std::fs::File::create(path)?;
        file.write_all(svg.as_bytes())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_point_cloud_creation() {
        let mut pc = PointCloud3D::new("Test");
        pc.add_points(&[1.0, 2.0, 3.0], &[0.0, 0.0, 0.0], &[0.0, 0.0, 0.0]);
        assert_eq!(pc.points.len(), 3);
    }

    #[test]
    fn test_point_cloud_bounding_box() {
        let mut pc = PointCloud3D::new("Test");
        pc.add_points(&[1.0, 2.0], &[1.0, 2.0], &[1.0, 2.0]);
        let (min_x, max_x, min_y, max_y, min_z, max_z) = pc.bounding_box();
        assert_eq!((min_x, max_x), (1.0, 2.0));
        assert_eq!((min_y, max_y), (1.0, 2.0));
        assert_eq!((min_z, max_z), (1.0, 2.0));
    }

    #[test]
    fn test_plot3d_html_generation() {
        let mut pc = PointCloud3D::new("Test");
        pc.add_points(&[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0], &[0.0, 1.0, 2.0]);

        let plot = Plot3D::new().add_point_cloud(pc);
        let html = plot.to_html();

        assert!(html.contains("THREE.Points"));
        assert!(html.contains("three.min.js"));
    }

    #[test]
    fn test_plot3d_svg_generation() {
        let mut pc = PointCloud3D::new("Test");
        pc.add_points(&[0.0, 1.0], &[0.0, 1.0], &[0.0, 1.0]);

        let plot = Plot3D::new().add_point_cloud(pc);
        let svg = plot.to_svg();

        assert!(svg.contains("<svg"));
        assert!(svg.contains("</svg>"));
    }

    #[test]
    fn test_colorize_by_depth() {
        let mut pc = PointCloud3D::new("Test");
        pc.add_points(&[0.0, 0.5, 1.0], &[0.0, 0.0, 0.0], &[0.0, 0.5, 1.0]);
        pc.colorize_by_depth();

        assert!(pc.points[0].color.r() < pc.points[2].color.r());
    }
}

#[cfg(test)]
mod camera_convention_tests {
    use super::*;

    /// The HTML camera must look along the SVG projection's view axis: the
    /// eye direction is orthogonal to both screen axes of `project` and on
    /// the viewer's side of the screen (`x_screen × y_screen`).
    #[test]
    fn html_camera_matches_the_svg_projection() {
        for (elev, azim) in [(30.0, 45.0), (0.0, 90.0), (60.0, -120.0), (-20.0, 10.0)] {
            let mut plot = Plot3D::new();
            plot.camera_angle = (elev, azim);
            let (cx, cy, cz) = plot.camera_position();
            let n = (cx * cx + cy * cy + cz * cz).sqrt();
            let eye = [cx / n, cy / n, cz / n];
            // Screen axes are project() applied to the unit vectors.
            let (ax, ay) = plot.project(1.0, 0.0, 0.0);
            let (bx, by) = plot.project(0.0, 1.0, 0.0);
            let (ccx, ccy) = plot.project(0.0, 0.0, 1.0);
            let sx = [ax, bx, ccx];
            let sy = [ay, by, ccy];
            let dot = |u: [f64; 3], v: [f64; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
            assert!(
                dot(eye, sx).abs() < 1e-12,
                "({elev}, {azim}): eye . x_screen"
            );
            assert!(
                dot(eye, sy).abs() < 1e-12,
                "({elev}, {azim}): eye . y_screen"
            );
            let cross = [
                sx[1] * sy[2] - sx[2] * sy[1],
                sx[2] * sy[0] - sx[0] * sy[2],
                sx[0] * sy[1] - sx[1] * sy[0],
            ];
            assert!(
                dot(eye, cross) > 0.99,
                "({elev}, {azim}): camera behind the screen"
            );
        }
    }
}
