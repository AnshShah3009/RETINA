//! OBJ (Wavefront Object) I/O
//!
//! OBJ is a common format for storing 3D mesh geometry.

use crate::Result;
use crate::georef::Frame;
use crate::mesh::TriangleMesh;
use crate::polygon::triangulate_face;
use cv_core::Error;
use cv_core::point_cloud::PointCloud;
use nalgebra::{Point3, Vector3};
use std::io::{BufRead, Write};

/// OBJ keywords that must be followed by whitespace to be read as a statement.
///
/// **Order matters:** the longest prefixes come first, so that `vn 1 1 1` is
/// matched as `vn` and not as an unspaced `v`.
const KEYWORDS: &[&str] = &["vn", "vt", "vp", "v", "f"];

/// Does `line` begin with the OBJ statement `keyword`?
///
/// The character after the keyword must be whitespace or the line must end
/// there; anything else means the token is not the keyword at all.
fn starts_with_keyword(line: &str, keyword: &str) -> bool {
    match line.strip_prefix(keyword) {
        Some(rest) => rest.is_empty() || rest.starts_with(char::is_whitespace),
        None => false,
    }
}

/// Return the statement keyword `line` starts with, if it is one of the known
/// OBJ keywords written without the separating space.
///
/// OBJ's grammar is line oriented, and exporters emit `v0.0 0.0 0.0` with no
/// space at all. The parser needs the space to tell the keyword from the first
/// coordinate, so such a line used to be skipped silently - which is worse than
/// an error, because every later `f` index then refers to a *different*
/// vertex. Reporting it keeps the mistake visible instead of shifting the whole
/// file by one.
fn unspaced_keyword(line: &str) -> Option<&'static str> {
    // Longest keyword the line actually begins with. `vn 1 1 1` must resolve to
    // `vn`, never to `v`, so the table is ordered longest-prefix-first and the
    // *first* prefix match wins - whether or not it is properly spaced.
    let keyword = KEYWORDS.iter().copied().find(|kw| line.starts_with(kw))?;
    let rest = &line[keyword.len()..];
    if rest.is_empty() || rest.starts_with(char::is_whitespace) {
        // A well-formed statement.
        return None;
    }
    Some(keyword)
}

/// Read the vertices of an OBJ file, with their colours and normals.
///
/// Colours come from `v x y z r g b` lines and are kept as they are if every
/// vertex has one. Normals are assigned through the faces (`f 1//3 ...`) if
/// that gives every vertex exactly one; in a file without faces the normals
/// belong to the vertices in order, and so does the normal of a vertex that no
/// face uses if the others are numbered like their vertices. Colours and normals that cannot be read are
/// left out; damaged coordinates are an error.
///
/// Points are `f32`. For map coordinates, use [`ObjMesh::read_with_offset`].
///
/// ```
/// let cloud = cv_io::read_obj("v 0 0 0 1 0 0\nv 1 0 0 0 0 1\n".as_bytes())?;
/// assert_eq!(cloud.colors.unwrap()[1].z, 1.0);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn read_obj<R: BufRead>(reader: R) -> Result<PointCloud> {
    let mesh = ObjMesh::read_in_frame(reader, &mut Frame::World, false)?;
    Ok(PointCloud {
        points: mesh.vertices,
        colors: mesh.colors,
        normals: mesh.normals,
    })
}

/// Parse one OBJ coordinate, rejecting non-finite values.
///
/// `f32::from_str` accepts "NaN", "inf" and "infinity": valid IEEE-754
/// spellings, not syntax errors. A single malformed coordinate therefore
/// produced a point at infinity that is indistinguishable from real data once
/// it is inside a `PointCloud`, and every bound, centroid and RANSAC threshold
/// computed from the cloud is then garbage.
fn parse_obj_coordinate(token: &str, axis: &str, line: &str, frame: &Frame) -> Result<f64> {
    let value = frame.parse(token).ok_or_else(|| {
        Error::ParseError(format!("Invalid {axis} coordinate: {token} in {line:?}"))
    })?;
    if !value.is_finite() {
        return Err(Error::ParseError(format!(
            "Non-finite {axis} coordinate: {token} in {line:?}"
        )));
    }
    Ok(value)
}

/// Colours and normals while a file is read.
#[derive(Default)]
struct Attributes {
    /// In step with the vertices as long as every one had a colour.
    colors: Vec<Point3<f32>>,
    /// The `vn` lines, `None` for a damaged one.
    normals: Vec<Option<Vector3<f32>>>,
    /// For each vertex the index of its normal, or `NO_NORMAL`.
    normal_of: Vec<usize>,
    /// Some vertex has several normals, or one that cannot be found.
    ambiguous: bool,
    has_faces: bool,
}

const NO_NORMAL: usize = usize::MAX;

impl Attributes {
    /// Note the colour behind the coordinates of a vertex, if there is one.
    ///
    /// Anything but three numbers is no colour: a single number is a weight.
    fn add_color(&mut self, tokens: &[&str], vertex: usize) {
        let mut channels = tokens.iter().map_while(|t| t.parse::<f32>().ok());
        let mut channel = || channels.next().filter(|c| c.is_finite());
        if let (Some(r), Some(g), Some(b)) = (channel(), channel(), channel())
            && self.colors.len() == vertex
        {
            self.colors.push(Point3::new(r, g, b));
        }
    }

    /// Note a `vn` line, or `None` for one without three numbers. MSVC programs
    /// print `-nan(ind)` for a face without area.
    fn add_normal(&mut self, line: &str) {
        let mut values = line.split_whitespace().skip(1).map(|t| t.parse().ok());
        let mut value = || values.next().flatten();
        self.normals.push(match (value(), value(), value()) {
            (Some(x), Some(y), Some(z)) => Some(Vector3::new(x, y, z)),
            _ => None,
        });
    }

    /// Note the normal of a face corner `v/vt/vn`, if it names one.
    fn assign_normal(&mut self, corner: &str, vertex: usize) {
        let Some(token) = corner.split('/').nth(2).filter(|t| !t.is_empty()) else {
            return;
        };
        let index = match token.parse::<i64>() {
            Ok(i) if i > 0 => usize::try_from(i - 1).ok(),
            Ok(i) if i < 0 => usize::try_from(i.unsigned_abs())
                .ok()
                .and_then(|back| self.normals.len().checked_sub(back)),
            _ => None,
        };
        let Some(index) = index else {
            self.ambiguous = true;
            return;
        };
        if self.normal_of.len() <= vertex {
            self.normal_of.resize(vertex + 1, NO_NORMAL);
        }
        let known = self.normal_of[vertex];
        if known == NO_NORMAL {
            self.normal_of[vertex] = index;
        } else if known != index {
            // Exporters repeat equal normals, which is no contradiction.
            let (old, new) = (self.normals.get(known), self.normals.get(index));
            self.ambiguous |= old.is_none() || old != new;
        }
    }

    /// Give the vertices that no face uses their own normal, which is known if
    /// the file numbers normals and vertices alike, as writers of one normal per
    /// vertex do. Returns whether every vertex then has an entry in `normal_of`.
    fn number_unused_vertices(&mut self, vertices: usize) -> bool {
        let alike = |(i, &normal): (usize, &usize)| normal == i || normal == NO_NORMAL;
        if self.normals.len() == vertices
            && !self.normal_of.is_empty()
            && self.normal_of.iter().enumerate().all(alike)
        {
            self.normal_of = (0..vertices).collect();
        }
        self.normal_of.len() == vertices
    }

    /// Store what covers every vertex in `mesh`.
    fn finish(mut self, mesh: &mut ObjMesh) {
        let n = mesh.vertices.len();
        if n == 0 {
            return;
        }
        let all_numbered = self.number_unused_vertices(n);
        mesh.colors = Some(self.colors).filter(|c| c.len() == n);
        mesh.normals = if !self.has_faces {
            let normals: Option<Vec<_>> = self.normals.into_iter().collect();
            normals.filter(|v| v.len() == n)
        } else if self.ambiguous || !all_numbered {
            None
        } else {
            // `NO_NORMAL` is out of range as well.
            let normal = |&i: &usize| self.normals.get(i).copied().flatten();
            self.normal_of.iter().map(normal).collect()
        };
    }
}

/// The 0-based vertex of a face corner (`v`, `v/vt`, `v//vn` or `v/vt/vn`),
/// given how many vertices have been read.
fn face_vertex(corner: &str, vertices: usize, line: &str) -> Result<usize> {
    let token = corner.split('/').next().unwrap_or(corner);
    let i = token
        .parse::<i128>()
        .map_err(|_| Error::ParseError(format!("Invalid face index: {corner}")))?;
    if i == 0 {
        return Err(Error::ParseError(format!(
            "OBJ face index is 1-based, got 0 in: {corner}"
        )));
    }
    // OBJ indices are 1-based, and a *negative* index is relative to the end
    // of the vertex list read so far (`-1` is the latest vertex). Streaming
    // exporters write `f -3 -2 -1`; it used to be rejected as an invalid index.
    let idx = if i > 0 {
        usize::try_from(i - 1).unwrap_or(usize::MAX)
    } else {
        usize::try_from(i.unsigned_abs())
            .ok()
            .and_then(|back| vertices.checked_sub(back))
            .ok_or_else(|| {
                Error::ParseError(format!(
                    "OBJ relative face index {i} reaches before the first vertex: only \
                     {vertices} read so far (in: {line:?})"
                ))
            })?
    };
    // Bound-check against the vertices read *so far*. Nothing else does:
    // `ObjMesh` and `TriangleMesh` both store faces as `usize`, so a
    // file-controlled index that addresses no vertex survives into a mesh whose
    // every consumer indexes `vertices[face[k]]` - ICP, normals, rasterisation -
    // and panics or reads unrelated memory. That includes a *forward*
    // reference, which OBJ does not allow, and an index near `usize::MAX`.
    if idx >= vertices {
        return Err(Error::ParseError(format!(
            "OBJ face index {i} is out of range: only {vertices} vertex/vertices have been \
             read so far (in: {line:?})"
        )));
    }
    Ok(idx)
}

/// Write a point cloud to OBJ, with its colours and normals if there is one for
/// every point. Colours are the common `v x y z r g b` extension.
pub fn write_obj<W: Write>(writer: &mut W, cloud: &PointCloud) -> Result<()> {
    write_vertices(writer, &cloud.points, &cloud.colors, &cloud.normals)?;
    Ok(())
}

/// Write the `v` and `vn` lines. Returns whether there are normals.
fn write_vertices<W: Write>(
    writer: &mut W,
    points: &[Point3<f32>],
    colors: &Option<Vec<Point3<f32>>>,
    normals: &Option<Vec<Vector3<f32>>>,
) -> Result<bool> {
    let colors = colors.as_ref().filter(|c| c.len() == points.len());
    let normals = normals.as_ref().filter(|n| n.len() == points.len());
    for (i, p) in points.iter().enumerate() {
        write!(writer, "v {} {} {}", p.x, p.y, p.z)?;
        if let Some(c) = colors.map(|colors| colors[i]) {
            write!(writer, " {} {} {}", c.x, c.y, c.z)?;
        }
        writeln!(writer)?;
    }
    for n in normals.into_iter().flatten() {
        writeln!(writer, "vn {} {} {}", n.x, n.y, n.z)?;
    }
    Ok(normals.is_some())
}

/// Mesh data structure for OBJ with faces (supports polygons, not just triangles)
#[derive(Debug, Clone)]
pub struct ObjMesh {
    pub vertices: Vec<Point3<f32>>,
    pub faces: Vec<Vec<usize>>, // Face indices (0-based), supports n-gons
    /// One colour per vertex, as in the file (usually 0 to 1).
    pub colors: Option<Vec<Point3<f32>>>,
    /// One normal per vertex. A file that gives a vertex several normals, for
    /// instance at a hard edge, is read without any.
    pub normals: Option<Vec<Vector3<f32>>>,
}

impl ObjMesh {
    pub fn new() -> Self {
        Self {
            vertices: Vec::new(),
            faces: Vec::new(),
            colors: None,
            normals: None,
        }
    }

    /// Convert to TriangleMesh, triangulating n-gons by ear clipping.
    ///
    /// An OBJ face is an arbitrary planar polygon, and only *convex* polygons
    /// can be split by a fan from their first vertex. For a concave face the fan
    /// covers area the polygon does not contain, so the mesh describes the
    /// face's convex hull: a U-shaped face of area 10 (a 4x4 square with a 2x3
    /// notch) came back as 19, and a ray fired down the middle of the notch -
    /// where there is no surface at all - hit a triangle at z = 0.
    ///
    /// That is not visible in `ObjMesh` itself, which stores the face's own
    /// indices: the geometry goes wrong at the boundary where `cv-3d` measures
    /// and ray-casts the `TriangleMesh` this function produces.
    ///
    /// Ear clipping is used for every polygon with four or more corners. The
    /// face is projected onto the plane of its Newell normal (the best-fit
    /// plane, which is exact for a planar face and stable for the slightly
    /// non-planar ones exporters do emit) and clipped in 2-D, with the winding
    /// direction taken from the projected signed area so a clockwise face is
    /// triangulated exactly like a counter-clockwise one. Emitted triangles keep
    /// the face's own winding.
    ///
    /// A hole that is joined to the outline by an edge used twice stays open.
    /// A corner that only repeats its neighbour gets no triangle of its own. A
    /// degenerate face - collinear corners, or an outline that crosses itself,
    /// where no ear exists - falls back to the fan, since such input has no
    /// correct triangulation.
    ///
    /// Vertex colours and normals are passed on if they cover all vertices.
    pub fn to_triangle_mesh(&self) -> TriangleMesh {
        let mut triangles: Vec<[usize; 3]> = Vec::with_capacity(self.faces.len());
        for face in &self.faces {
            triangulate_face(&self.vertices, face, &mut triangles);
        }
        let n = self.vertices.len();
        TriangleMesh {
            vertices: self.vertices.clone(),
            faces: triangles,
            normals: self.normals.clone().filter(|v| v.len() == n),
            colors: self.colors.clone().filter(|v| v.len() == n),
        }
    }

    /// Read a mesh with faces from OBJ, and with the vertex colours and normals
    /// under the conditions given for [`read_obj`].
    pub fn read<R: BufRead>(reader: R) -> Result<Self> {
        Self::read_in_frame(reader, &mut Frame::World, true)
    }

    /// Read an OBJ mesh whose coordinates are too large for `f32`.
    ///
    /// Returns the mesh relative to an offset, and that offset: `offset +
    /// vertex`, computed in `f64`, is the coordinate in the file. The offset is
    /// the first vertex rounded to whole units, or zero without vertices.
    ///
    /// ```
    /// let obj = "v 500000 5000000 420\nv 500000.01 5000000.02 420\n";
    /// let (mesh, offset) = cv_io::ObjMesh::read_with_offset(obj.as_bytes())?;
    /// assert!((offset.y + mesh.vertices[1].y as f64 - 5_000_000.02).abs() < 1e-6);
    /// # Ok::<(), cv_core::Error>(())
    /// ```
    pub fn read_with_offset<R: BufRead>(reader: R) -> Result<(Self, Vector3<f64>)> {
        let mut frame = Frame::Local(None);
        let mesh = Self::read_in_frame(reader, &mut frame, true)?;
        Ok((mesh, frame.offset()))
    }

    /// Without `keep_faces` the faces only serve to assign the normals, and
    /// damaged ones are skipped.
    fn read_in_frame<R: BufRead>(reader: R, frame: &mut Frame, keep_faces: bool) -> Result<Self> {
        let mut mesh = Self::new();
        let mut attributes = Attributes::default();

        for line in reader.lines() {
            let line = line?;
            let line = line.split('#').next().unwrap_or_default().trim();

            if line.is_empty() {
                continue;
            }

            if let Some(kw) = unspaced_keyword(line) {
                return Err(Error::ParseError(format!(
                    "OBJ statement '{kw}' is not followed by a space: {line:?}"
                )));
            }

            if starts_with_keyword(line, "v") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                // A `v` line with fewer than three coordinates is malformed. The
                // old `parts.len() >= 4` guard dropped it silently, so the vertex
                // vanished and every later `f` index referred to a different
                // vertex - a plausible-wrong-result rather than a report.
                if parts.len() < 4 {
                    return Err(Error::ParseError(format!(
                        "OBJ vertex line needs 3 coordinates, got {}: {line:?}",
                        parts.len().saturating_sub(1)
                    )));
                }
                let x = parse_obj_coordinate(parts[1], "x", line, frame)?;
                let y = parse_obj_coordinate(parts[2], "y", line, frame)?;
                let z = parse_obj_coordinate(parts[3], "z", line, frame)?;
                let vertex = frame.point(x, y, z);
                if !vertex.coords.iter().all(|c| c.is_finite()) {
                    return Err(Error::ParseError(format!(
                        "Non-finite coordinate: too far from the first vertex for f32 in {line:?}"
                    )));
                }
                attributes.add_color(&parts[4..], mesh.vertices.len());
                mesh.vertices.push(vertex);
            } else if starts_with_keyword(line, "vn") {
                attributes.add_normal(line);
            } else if starts_with_keyword(line, "f") {
                attributes.has_faces = true;
                if !keep_faces {
                    for corner in line.split_whitespace().skip(1).filter(|c| c.contains('/')) {
                        if let Ok(v) = face_vertex(corner, mesh.vertices.len(), line) {
                            attributes.assign_normal(corner, v);
                        }
                    }
                    continue;
                }
                let parts: Vec<&str> = line.split_whitespace().collect();
                // A face needs at least three corners. The old
                // `parts.len() >= 4` guard dropped a shorter one silently, so
                // the mesh simply came out with fewer faces than the file
                // declares and nothing said which line went missing.
                if parts.len() < 4 {
                    return Err(Error::ParseError(format!(
                        "OBJ face line needs at least 3 indices, got {}: {line:?}",
                        parts.len().saturating_sub(1)
                    )));
                }
                let mut face = Vec::with_capacity(parts.len() - 1);
                for corner in &parts[1..] {
                    let vertex = face_vertex(corner, mesh.vertices.len(), line)?;
                    attributes.assign_normal(corner, vertex);
                    face.push(vertex);
                }
                mesh.faces.push(face);
            }
        }

        attributes.finish(&mut mesh);
        Ok(mesh)
    }

    /// Write mesh to OBJ format, with the colours and normals if there is one for
    /// every vertex.
    pub fn write<W: Write>(&self, writer: &mut W) -> Result<()> {
        let normals = write_vertices(writer, &self.vertices, &self.colors, &self.normals)?;

        for face in &self.faces {
            write!(writer, "f")?;
            for &idx in face {
                // OBJ uses 1-based indexing
                write!(writer, " {}", idx + 1)?;
                if normals {
                    write!(writer, "//{}", idx + 1)?;
                }
            }
            writeln!(writer)?;
        }

        Ok(())
    }
}

impl Default for ObjMesh {
    fn default() -> Self {
        Self::new()
    }
}
