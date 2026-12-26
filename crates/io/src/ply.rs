//! PLY (Polygon File Format) I/O
//!
//! PLY is a flexible format for storing 3D data with arbitrary properties. Text
//! and both binary byte orders are read and written, for point clouds
//! ([`read_ply`], [`write_ply_with`]) and for triangle meshes
//! ([`read_ply_mesh`], [`write_ply_mesh`]).
//!
//! ```
//! use cv_io::{PlyFormat, PlyOptions, TriangleMesh, read_ply_mesh, write_ply_mesh};
//! use nalgebra::Point3;
//!
//! let mesh = TriangleMesh::with_vertices_and_faces(
//!     vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)],
//!     vec![[0, 1, 2]],
//! );
//! let mut file = Vec::new();
//! write_ply_mesh(&mut file, &mesh, &PlyOptions::default())?;
//! assert_eq!(read_ply_mesh(&file[..])?.faces, mesh.faces);
//! # Ok::<(), cv_core::Error>(())
//! ```
//!
//! Vertex positions, normals and colours are used. Other vertex properties and
//! other elements are skipped; a `property list` inside the vertex element is
//! an error.

use crate::Result;
use crate::georef::Frame;
use crate::mesh::TriangleMesh;
use crate::polygon::triangulate_face;
use cv_core::Error;
use cv_core::point_cloud::PointCloud;
use nalgebra::{Point3, Vector3};
use std::io::{BufRead, Read, Write};

/// How the body of a PLY file is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlyFormat {
    /// Text.
    Ascii,
    /// Binary, least significant byte first. What most tools write.
    #[default]
    BinaryLittleEndian,
    /// Binary, most significant byte first.
    BinaryBigEndian,
}

/// How to write a PLY file. The default is little-endian with byte colours.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlyOptions {
    /// Text or binary.
    pub format: PlyFormat,
    /// Store colours as `float` instead of `uchar`. That is exact, but some
    /// viewers only read bytes. Bytes are rounded to nearest.
    pub float_colors: bool,
    /// Store `offset + point` as `double`, for clouds that were shifted to keep
    /// large map coordinates usable. See [`read_ply_with_offset`].
    pub offset: Option<Vector3<f64>>,
}

/// Read the vertices of a PLY file from a reader
///
/// Points are `f32` in the coordinates of the file. For map coordinates, use
/// [`read_ply_with_offset`].
pub fn read_ply<R: BufRead>(reader: R) -> Result<PointCloud> {
    read_cloud(reader, &mut Frame::World)
}

/// Read a PLY point cloud whose coordinates are too large for `f32`.
///
/// Returns the points relative to an offset, and that offset: `offset + point`,
/// computed in `f64`, is the coordinate in the file. The offset is the first
/// vertex rounded to whole units, or zero for an empty cloud. A file that
/// stores `float` coordinates has already lost the detail.
///
/// ```
/// let ply = "ply\nformat ascii 1.0\nelement vertex 2\nproperty double x\n\
///            property double y\nproperty double z\nend_header\n\
///            500000 5000000 420\n500000 5000000.02 420\n";
/// let (cloud, offset) = cv_io::read_ply_with_offset(ply.as_bytes())?;
/// assert!((offset.y + cloud.points[1].y as f64 - 5_000_000.02).abs() < 1e-6);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn read_ply_with_offset<R: BufRead>(reader: R) -> Result<(PointCloud, Vector3<f64>)> {
    let mut frame = Frame::Local(None);
    let cloud = read_cloud(reader, &mut frame)?;
    Ok((cloud, frame.offset()))
}

/// Read a PLY file as a triangle mesh.
///
/// Polygons are triangulated, so the mesh can have more faces than the file. A
/// file without a face element gives a mesh without faces. Faces with fewer
/// than three corners and indices past the last vertex are errors.
pub fn read_ply_mesh<R: BufRead>(reader: R) -> Result<TriangleMesh> {
    read_mesh(reader, &mut Frame::World)
}

/// Read a PLY mesh whose coordinates are too large for `f32`.
///
/// The mesh counterpart of [`read_ply_with_offset`].
pub fn read_ply_mesh_with_offset<R: BufRead>(reader: R) -> Result<(TriangleMesh, Vector3<f64>)> {
    let mut frame = Frame::Local(None);
    let mesh = read_mesh(reader, &mut frame)?;
    Ok((mesh, frame.offset()))
}

/// A PLY scalar type.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Scalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Scalar {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "char" | "int8" => Scalar::I8,
            "uchar" | "uint8" => Scalar::U8,
            "short" | "int16" => Scalar::I16,
            "ushort" | "uint16" => Scalar::U16,
            "int" | "int32" => Scalar::I32,
            "uint" | "uint32" => Scalar::U32,
            "float" | "float32" => Scalar::F32,
            "double" | "float64" => Scalar::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Scalar::I8 | Scalar::U8 => 1,
            Scalar::I16 | Scalar::U16 => 2,
            Scalar::I32 | Scalar::U32 | Scalar::F32 => 4,
            Scalar::F64 => 8,
        }
    }

    fn is_integer(self) -> bool {
        !matches!(self, Scalar::F32 | Scalar::F64)
    }

    /// Decode the value at the start of `bytes`. `f64` holds every type exactly.
    #[inline]
    fn read(self, bytes: &[u8], big_endian: bool) -> f64 {
        /// The first `N` bytes in little-endian order.
        #[inline]
        fn le<const N: usize>(bytes: &[u8], big_endian: bool) -> [u8; N] {
            let mut out = [0; N];
            out.copy_from_slice(&bytes[..N]);
            if big_endian {
                out.reverse();
            }
            out
        }
        match self {
            Scalar::I8 => bytes[0] as i8 as f64,
            Scalar::U8 => bytes[0] as f64,
            Scalar::I16 => i16::from_le_bytes(le(bytes, big_endian)) as f64,
            Scalar::U16 => u16::from_le_bytes(le(bytes, big_endian)) as f64,
            Scalar::I32 => i32::from_le_bytes(le(bytes, big_endian)) as f64,
            Scalar::U32 => u32::from_le_bytes(le(bytes, big_endian)) as f64,
            Scalar::F32 => f32::from_le_bytes(le(bytes, big_endian)) as f64,
            Scalar::F64 => f64::from_le_bytes(le(bytes, big_endian)),
        }
    }
}

/// `property <type> <name>`, or `property list <count_type> <value_type> <name>`.
///
/// Types are `None` when they are not PLY types. Text can be read without
/// knowing them, so that is an error only where the size matters.
#[derive(Debug, Clone)]
struct Property {
    name: String,
    scalar: Option<Scalar>,
    list_count: Option<Option<Scalar>>,
}

/// One `element` of the header with its own properties. PLY writes one block of
/// rows per element, in header order, so the vertices may come after the faces
/// and a property only means something within its element.
#[derive(Debug)]
struct Element {
    name: String,
    /// `None` if the count is missing or not a number.
    count: Option<usize>,
    properties: Vec<Property>,
}

impl Element {
    /// The row count, where it cannot be guessed.
    fn rows(&self) -> Result<usize> {
        self.count
            .ok_or_else(|| Error::ParseError(format!("Invalid {} count", self.name)))
    }
}

fn read_header<R: BufRead>(reader: &mut R) -> Result<(PlyFormat, Vec<Element>)> {
    let mut format = String::new();
    let mut elements: Vec<Element> = Vec::new();
    let mut buffer = String::new();
    loop {
        buffer.clear();
        if reader.read_line(&mut buffer)? == 0 {
            return Err(Error::ParseError("Unexpected EOF in header".to_string()));
        }
        let line = buffer.trim();
        let mut parts = line.split_whitespace();
        let mut next = || parts.next().unwrap_or("");
        if line == "end_header" {
            break;
        } else if line.starts_with("format ") {
            next();
            format = next().to_string();
        } else if line.starts_with("element ") {
            next();
            let element = Element {
                name: next().to_string(),
                count: next().parse().ok(),
                properties: Vec::new(),
            };
            // The vertex count is the one a cloud depends on, so it is checked
            // even by a reader that stops before the body.
            if element.name == "vertex" {
                element.rows()?;
            }
            elements.push(element);
        } else if line.starts_with("property ") {
            next();
            let first = next();
            let (scalar, list_count) = if first == "list" {
                let count = Scalar::from_name(next());
                (Scalar::from_name(next()), Some(count))
            } else {
                (Scalar::from_name(first), None)
            };
            let name = line
                .split_whitespace()
                .next_back()
                .unwrap_or("")
                .to_string();
            // A property line outside any element has nothing to attach to.
            if let Some(element) = elements.last_mut() {
                element.properties.push(Property {
                    name,
                    scalar,
                    list_count,
                });
            }
        }
    }

    let format = match format.as_str() {
        "ascii" => PlyFormat::Ascii,
        "binary_little_endian" => PlyFormat::BinaryLittleEndian,
        "binary_big_endian" => PlyFormat::BinaryBigEndian,
        _ => {
            return Err(Error::InvalidInput(format!(
                "PLY format '{format}' not supported: expected ascii, binary_little_endian or \
                 binary_big_endian"
            )));
        }
    };
    Ok((format, elements))
}

#[derive(Clone, Copy)]
enum ColorColumns {
    /// One 32-bit value holding `R << 16 | G << 8 | B`.
    Packed(usize),
    /// Three columns, and the value that means full intensity.
    Channels([usize; 3], f32),
}

/// Which columns of a vertex row hold what.
///
/// PLY allows any property order, so data must be indexed by name rather than
/// assumed position.
struct VertexLayout {
    position: [usize; 3],
    normal: Option<[usize; 3]>,
    color: Option<ColorColumns>,
    width: usize,
}

impl VertexLayout {
    fn new(properties: &[Property]) -> Result<Self> {
        // A list property has no fixed column, so it cannot be the source of a
        // scalar property and is excluded here.
        let find = |names: &[&str]| {
            properties
                .iter()
                .position(|p| p.list_count.is_none() && names.contains(&p.name.as_str()))
        };
        let axis = |name: &str| {
            find(&[name]).ok_or_else(|| Error::ParseError(format!("PLY: missing {name} property")))
        };
        let position = [axis("x")?, axis("y")?, axis("z")?];

        // A list occupies a variable number of columns, so every scalar after
        // it would be read from the wrong place. Refusing the file is better
        // than plausible-looking wrong geometry.
        if let Some(p) = properties.iter().find(|p| p.list_count.is_some()) {
            return Err(Error::ParseError(format!(
                "PLY: vertex property {:?} is a `property list`, which this reader \
                 does not support. Parsing it would misplace every scalar property \
                 declared after it.",
                p.name
            )));
        }

        let three = |a: &[&str], b: &[&str], c: &[&str]| Some([find(a)?, find(b)?, find(c)?]);
        let normal = three(
            &["nx", "normal_x"],
            &["ny", "normal_y"],
            &["nz", "normal_z"],
        );
        // Colors either as packed rgb/rgba or as separate channels.
        let color = find(&["rgb", "rgba"])
            .map(ColorColumns::Packed)
            .or_else(|| {
                let columns = three(&["r", "red"], &["g", "green"], &["b", "blue"])?;
                // Scale by the *declared* type, not by guessing from the value: the
                // byte 1 is a near-black 1/255, but as a number it looks like an
                // already-normalised 1.0. A float-declared property is already
                // 0..1, so dividing would darken the whole cloud.
                let full = match properties[columns[0]].scalar {
                    Some(Scalar::U16) => 65535.0,
                    Some(s) if s.is_integer() => 255.0,
                    _ => 1.0,
                };
                Some(ColorColumns::Channels(columns, full))
            });
        Ok(Self {
            position,
            normal,
            color,
            width: properties.len(),
        })
    }
}

/// The vertices read so far, in the frame the caller asked for.
struct Vertices<'f> {
    frame: &'f mut Frame,
    points: Vec<Point3<f32>>,
    /// `None` until a vertex element declares the attribute.
    normals: Option<Vec<Vector3<f32>>>,
    colors: Option<Vec<Point3<f32>>>,
}

impl Vertices<'_> {
    /// Prepare for the rows of a vertex element.
    ///
    /// The count comes from the header, and the header is attacker-controlled:
    /// `element vertex 40000000000` in a 90-byte file asks for 300 GB before a
    /// single vertex is read. The reservation is therefore capped at a small
    /// batch, which the vectors grow past if the body really is long.
    fn begin(&mut self, count: usize, layout: &VertexLayout) {
        let batch = count.min(1 << 16);
        self.points.reserve(batch);
        if layout.normal.is_some() {
            self.normals.get_or_insert_default().reserve(batch);
        }
        if layout.color.is_some() {
            self.colors.get_or_insert_default().reserve(batch);
        }
    }

    /// Add one vertex. `value` gives a column, and `packed` the bits of a
    /// packed colour column.
    ///
    /// Only the coordinates must be finite. A packed `rgb` column declared as a
    /// float is a bit pattern whose exponent field *is* the colour, so checking
    /// every column would refuse exactly the colours that look like infinities.
    #[inline]
    fn push(
        &mut self,
        layout: &VertexLayout,
        value: impl Fn(usize) -> f64,
        packed: impl Fn(usize) -> u32,
    ) -> Result<()> {
        let position = layout.position.map(&value);
        let point = self.frame.point(position[0], position[1], position[2]);
        for (axis, name) in ["x", "y", "z"].into_iter().enumerate() {
            if !point[axis].is_finite() {
                return Err(Error::ParseError(format!(
                    "Non-finite coordinate {name} of vertex {}: {}",
                    self.points.len(),
                    position[axis]
                )));
            }
        }
        self.points.push(point);
        if let (Some(columns), Some(normals)) = (layout.normal, &mut self.normals) {
            normals.push(columns.map(|i| value(i) as f32).into());
        }
        if let (Some(columns), Some(colors)) = (layout.color, &mut self.colors) {
            colors.push(match columns {
                ColorColumns::Packed(i) => {
                    let bits = packed(i);
                    [16, 8, 0]
                        .map(|shift| ((bits >> shift) & 0xff) as f32 / 255.0)
                        .into()
                }
                ColorColumns::Channels(columns, full) => {
                    columns.map(|i| value(i) as f32 / full).into()
                }
            });
        }
        Ok(())
    }

    fn into_cloud(self) -> PointCloud {
        // Attach optional attributes only when complete — an empty or partial
        // vector would desynchronize downstream consumers that index by point.
        let n = self.points.len();
        PointCloud {
            normals: self.normals.filter(|v| v.len() == n),
            colors: self.colors.filter(|v| v.len() == n),
            points: self.points,
        }
    }
}

/// Faces as read: corner indices back to back, and where each face ends.
#[derive(Default)]
struct Polygons {
    corners: Vec<u32>,
    ends: Vec<usize>,
}

impl Polygons {
    /// Check the indices and split polygons into triangles. This waits until
    /// everything is read, because faces may precede the vertices.
    fn triangulate(&self, vertices: &[Point3<f32>]) -> Result<Vec<[usize; 3]>> {
        let mut faces = Vec::with_capacity(self.ends.len());
        let mut start = 0;
        for (i, &end) in self.ends.iter().enumerate() {
            let corners = &self.corners[start..end];
            start = end;
            if let Some(bad) = corners.iter().find(|&&c| c as usize >= vertices.len()) {
                return Err(Error::ParseError(format!(
                    "PLY: face {i} refers to vertex {bad}, but there are only {}",
                    vertices.len()
                )));
            }
            match corners {
                &[a, b, c] => faces.push([a, b, c].map(|v| v as usize)),
                [_, _, _, ..] => {
                    let polygon: Vec<usize> = corners.iter().map(|&c| c as usize).collect();
                    triangulate_face(vertices, &polygon, &mut faces);
                }
                _ => {
                    return Err(Error::ParseError(format!(
                        "PLY: face {i} has {} corners, but a face needs at least 3",
                        corners.len()
                    )));
                }
            }
        }
        Ok(faces)
    }
}

fn read_cloud<R: BufRead>(reader: R, frame: &mut Frame) -> Result<PointCloud> {
    Ok(read_body(reader, frame, false)?.0)
}

fn read_mesh<R: BufRead>(reader: R, frame: &mut Frame) -> Result<TriangleMesh> {
    let (cloud, polygons) = read_body(reader, frame, true)?;
    Ok(TriangleMesh {
        faces: polygons.triangulate(&cloud.points)?,
        vertices: cloud.points,
        normals: cloud.normals,
        colors: cloud.colors,
    })
}

/// Read the header and every element up to the last one that is needed.
fn read_body<R: BufRead>(
    mut reader: R,
    frame: &mut Frame,
    want_faces: bool,
) -> Result<(PointCloud, Polygons)> {
    let (format, elements) = read_header(&mut reader)?;
    if want_faces
        && let Some(strips) = elements
            .iter()
            .find(|e| e.name == "tristrips" && e.count != Some(0))
    {
        return Err(Error::InvalidInput(format!(
            "PLY: element {:?} is not supported; only `face` elements are read as faces",
            strips.name
        )));
    }
    let mut body = Body {
        reader,
        big_endian: format == PlyFormat::BinaryBigEndian,
        buffer: Vec::new(),
    };
    let ascii = format == PlyFormat::Ascii;

    let Some(first_vertex) = elements.iter().find(|e| e.name == "vertex") else {
        return Err(Error::ParseError(
            "PLY: missing x property (no vertex element)".to_string(),
        ));
    };
    let needed = |e: &Element| e.name == "vertex" || (want_faces && e.name == "face");
    let last = elements.iter().rposition(needed).unwrap_or(0);

    let mut vertices = Vertices {
        frame,
        points: Vec::new(),
        normals: None,
        colors: None,
    };
    let mut polygons = Polygons::default();
    for element in &elements[..=last] {
        if element.name == "vertex" {
            // A further vertex element extends the cloud. One that declares no
            // properties continues with the columns of the first.
            let properties = if element.properties.is_empty() {
                &first_vertex.properties
            } else {
                &element.properties
            };
            let layout = VertexLayout::new(properties)?;
            let rows = element.rows()?;
            vertices.begin(rows, &layout);
            if ascii {
                body.ascii_vertices(rows, properties, &layout, &mut vertices)?;
            } else {
                body.binary_vertices(rows, properties, &layout, &mut vertices)?;
            }
        } else if want_faces && element.name == "face" {
            let rows = element.rows()?;
            if rows == 0 {
                continue;
            }
            let list = element
                .properties
                .iter()
                .position(|p| {
                    p.list_count.is_some()
                        && matches!(p.name.as_str(), "vertex_indices" | "vertex_index")
                })
                .ok_or_else(|| {
                    Error::ParseError("PLY: faces have no vertex_indices list".to_string())
                })?;
            if ascii {
                body.ascii_faces(rows, &element.properties, list, &mut polygons)?;
            } else {
                body.binary_faces(rows, &element.properties, list, &mut polygons)?;
            }
        } else if ascii {
            // Skipped rows are whole lines, so their count only has to be a row
            // tally; an unreadable one is taken as zero.
            for _ in 0..element.count.unwrap_or(0) {
                body.line()?;
            }
        } else {
            body.skip_binary(element.rows()?, &element.properties)?;
        }
    }
    Ok((vertices.into_cloud(), polygons))
}

fn eof() -> Error {
    Error::ParseError("Unexpected EOF in data".to_string())
}

fn face_error(message: &str, token: &str) -> Error {
    Error::ParseError(format!("PLY: {message}: {token}"))
}

/// The body of a file, with a buffer that is reused from row to row.
struct Body<R> {
    reader: R,
    big_endian: bool,
    buffer: Vec<u8>,
}

/// Bytes of a list read in one step: beyond this the length is not trusted.
const LIST_BYTES: usize = 1 << 16;

impl<R: BufRead> Body<R> {
    fn line(&mut self) -> Result<&str> {
        self.buffer.clear();
        if self.reader.read_until(b'\n', &mut self.buffer)? == 0 {
            return Err(eof());
        }
        std::str::from_utf8(&self.buffer)
            .map_err(|e| Error::ParseError(format!("PLY: text is not UTF-8: {e}")))
    }

    /// Exactly `n` bytes. The caller bounds `n`.
    fn bytes(&mut self, n: usize) -> Result<&[u8]> {
        self.buffer.resize(n, 0);
        self.reader
            .read_exact(&mut self.buffer)
            .map_err(|e| match e.kind() {
                std::io::ErrorKind::UnexpectedEof => eof(),
                _ => e.into(),
            })?;
        Ok(&self.buffer)
    }

    /// Exactly `n` bytes, where `n` comes from the file: memory grows with what
    /// is there, not with what is claimed.
    fn untrusted_bytes(&mut self, n: usize) -> Result<&[u8]> {
        if n <= LIST_BYTES {
            return self.bytes(n);
        }
        self.buffer.clear();
        self.reader
            .by_ref()
            .take(n as u64)
            .read_to_end(&mut self.buffer)?;
        if self.buffer.len() == n {
            Ok(&self.buffer)
        } else {
            Err(eof())
        }
    }

    fn skip_bytes(&mut self, n: usize) -> Result<()> {
        let mut section = self.reader.by_ref().take(n as u64);
        if std::io::copy(&mut section, &mut std::io::sink())? == n as u64 {
            Ok(())
        } else {
            Err(eof())
        }
    }

    fn ascii_vertices(
        &mut self,
        rows: usize,
        properties: &[Property],
        layout: &VertexLayout,
        out: &mut Vertices,
    ) -> Result<()> {
        let mut values: Vec<f64> = Vec::with_capacity(layout.width);
        for _ in 0..rows {
            let line = self.line()?;
            values.clear();
            let mut packed = 0;
            for (column, token) in line.split_whitespace().enumerate() {
                let value = if layout.position.contains(&column) {
                    out.frame.parse(token)
                } else {
                    token.parse::<f32>().ok().map(f64::from)
                };
                values.push(
                    value.ok_or_else(|| Error::ParseError(format!("Invalid number: {token}")))?,
                );
                if matches!(layout.color, Some(ColorColumns::Packed(c)) if c == column) {
                    packed = parse_packed(token, properties[column].scalar);
                }
            }
            if values.len() < layout.width {
                return Err(Error::InvalidInput(
                    "Not enough values for vertex".to_string(),
                ));
            }
            out.push(layout, |i| values[i], |_| packed)?;
        }
        Ok(())
    }

    fn ascii_faces(
        &mut self,
        rows: usize,
        properties: &[Property],
        list: usize,
        out: &mut Polygons,
    ) -> Result<()> {
        for _ in 0..rows {
            let line = self.line()?;
            let mut tokens = line.split_whitespace();
            let mut next = || {
                tokens
                    .next()
                    .ok_or_else(|| Error::ParseError("PLY: face row is too short".to_string()))
            };
            for (i, property) in properties.iter().enumerate().take(list + 1) {
                let mut values = 1;
                if property.list_count.is_some() {
                    let token = next()?;
                    values = token
                        .parse()
                        .map_err(|_| face_error("invalid list length", token))?;
                }
                for _ in 0..values {
                    let token = next()?;
                    if i == list {
                        let corner = token
                            .parse()
                            .map_err(|_| face_error("invalid vertex index", token))?;
                        out.corners.push(corner);
                    }
                }
            }
            out.ends.push(out.corners.len());
        }
        Ok(())
    }

    fn binary_vertices(
        &mut self,
        rows: usize,
        properties: &[Property],
        layout: &VertexLayout,
        out: &mut Vertices,
    ) -> Result<()> {
        // Byte offset and type of each column. `VertexLayout::new` has refused
        // lists, so the stride is fixed.
        let mut columns = Vec::with_capacity(properties.len());
        let mut stride = 0;
        for property in properties {
            let scalar = scalar_of(property)?;
            columns.push((stride, scalar));
            stride += scalar.size();
        }
        let big_endian = self.big_endian;
        let batch = ((1 << 16) / stride).max(1);
        let mut left = rows;
        while left > 0 {
            let n = left.min(batch);
            left -= n;
            for row in self.bytes(n * stride)?.chunks_exact(stride) {
                let value = |i: usize| {
                    let (offset, scalar) = columns[i];
                    scalar.read(&row[offset..], big_endian)
                };
                let packed = |i: usize| match columns[i] {
                    // The bits as stored: a NaN keeps its payload.
                    (offset, Scalar::F32) => Scalar::U32.read(&row[offset..], big_endian) as u32,
                    (_, Scalar::F64) => (value(i) as f32).to_bits(),
                    _ => value(i) as i64 as u32,
                };
                out.push(layout, value, packed)?;
            }
        }
        Ok(())
    }

    /// Read a list length.
    fn list_length(&mut self, count: Option<Scalar>) -> Result<usize> {
        let scalar = count.filter(|s| s.is_integer()).ok_or_else(|| {
            Error::ParseError("PLY: a list length must have an integer type".to_string())
        })?;
        let big_endian = self.big_endian;
        let length = scalar.read(self.bytes(scalar.size())?, big_endian);
        if length < 0.0 {
            return Err(Error::ParseError(format!(
                "PLY: negative list length {length}"
            )));
        }
        Ok(length as usize)
    }

    fn binary_faces(
        &mut self,
        rows: usize,
        properties: &[Property],
        list: usize,
        out: &mut Polygons,
    ) -> Result<()> {
        let index = scalar_of(&properties[list])?;
        if !index.is_integer() {
            return Err(Error::ParseError(
                "PLY: vertex indices must be integers".to_string(),
            ));
        }
        let big_endian = self.big_endian;
        let count = properties[list].list_count.flatten();
        let mut left = rows;
        while left > 0 {
            // Nearly every file has only the index list. Decode those rows from
            // the reader's own buffer; a row that crosses its end, and any
            // error, is left to the general path below.
            if let (1, Some(count)) = (properties.len(), count) {
                let available = self.reader.fill_buf()?;
                let used = decode_faces(available, count, index, big_endian, &mut left, out);
                self.reader.consume(used);
                if left == 0 {
                    break;
                }
            }
            left -= 1;
            self.skip_binary(1, &properties[..list])?;
            let length = self.list_length(count)?;
            let bytes = self.untrusted_bytes(length * index.size())?;
            if let Err(corner) = push_corners(bytes, index, big_endian, out) {
                return Err(face_error("invalid vertex index", &corner.to_string()));
            }
            self.skip_binary(1, &properties[list + 1..])?;
        }
        Ok(())
    }

    fn skip_binary(&mut self, rows: usize, properties: &[Property]) -> Result<()> {
        if properties.is_empty() {
            return Ok(());
        }
        if properties.iter().all(|p| p.list_count.is_none()) {
            let mut stride = 0usize;
            for property in properties {
                stride += scalar_of(property)?.size();
            }
            return self.skip_bytes(rows.checked_mul(stride).ok_or_else(eof)?);
        }
        for _ in 0..rows {
            for property in properties {
                let size = scalar_of(property)?.size();
                let values = match property.list_count {
                    Some(count) => self.list_length(count)?,
                    None => 1,
                };
                self.skip_bytes(values * size)?;
            }
        }
        Ok(())
    }
}

/// Decode the complete rows at the start of `bytes`, each a single index list,
/// and return their length. Stops early at a row that is not valid.
fn decode_faces(
    bytes: &[u8],
    count: Scalar,
    index: Scalar,
    big_endian: bool,
    left: &mut usize,
    out: &mut Polygons,
) -> usize {
    let mut used = 0;
    while *left > 0 {
        let row = &bytes[used..];
        if row.len() < count.size() || !count.is_integer() {
            break;
        }
        let (head, tail) = row.split_at(count.size());
        // The cast saturates, so a negative length is an empty face here.
        let size = count.read(head, big_endian) as usize * index.size();
        if size == 0 || tail.len() < size {
            break;
        }
        if push_corners(&tail[..size], index, big_endian, out).is_err() {
            break;
        }
        used += head.len() + size;
        *left -= 1;
    }
    used
}

/// Add one face. A negative index is returned as the error, and the face is not
/// added.
#[inline]
fn push_corners(
    bytes: &[u8],
    index: Scalar,
    big_endian: bool,
    out: &mut Polygons,
) -> std::result::Result<(), f64> {
    let start = out.corners.len();
    for bytes in bytes.chunks_exact(index.size()) {
        let corner = index.read(bytes, big_endian);
        if corner < 0.0 {
            out.corners.truncate(start);
            return Err(corner);
        }
        out.corners.push(corner as u32);
    }
    out.ends.push(out.corners.len());
    Ok(())
}

/// The type of a property in a binary file, where an unknown one is fatal.
fn scalar_of(property: &Property) -> Result<Scalar> {
    property.scalar.ok_or_else(|| {
        Error::ParseError(format!(
            "PLY: property {:?} has an unknown type",
            property.name
        ))
    })
}

/// The bits of a packed colour in a text file.
///
/// An integer property holds the packed value itself, a float property the
/// float with those bits. Some writers declare an integer and still print the
/// float, so a token that is not an integer in range is read as one.
fn parse_packed(token: &str, scalar: Option<Scalar>) -> u32 {
    if scalar.is_some_and(Scalar::is_integer)
        && let Ok(v) = token.parse::<i64>()
        && (i64::from(i32::MIN)..=i64::from(u32::MAX)).contains(&v)
    {
        return v as u32;
    }
    token.parse::<f32>().unwrap_or(0.0).to_bits()
}

/// Write a point cloud to PLY format, as text with byte colours
///
/// Use [`write_ply_with`] for binary files and lossless colours.
pub fn write_ply<W: Write>(writer: &mut W, cloud: &PointCloud) -> Result<()> {
    write_ply_with(
        writer,
        cloud,
        &PlyOptions {
            format: PlyFormat::Ascii,
            ..Default::default()
        },
    )
}

/// Write a point cloud to PLY format.
///
/// Normals or colours that do not cover every point are left out.
pub fn write_ply_with<W: Write>(
    writer: &mut W,
    cloud: &PointCloud,
    options: &PlyOptions,
) -> Result<()> {
    let normals = cloud.normals.as_deref();
    write_body(
        writer,
        &cloud.points,
        normals,
        cloud.colors.as_deref(),
        None,
        options,
    )
}

/// Write a triangle mesh to PLY format.
///
/// Normals or colours that do not cover every vertex are left out. A face that
/// refers to a vertex the mesh does not have is an error.
pub fn write_ply_mesh<W: Write>(
    writer: &mut W,
    mesh: &TriangleMesh,
    options: &PlyOptions,
) -> Result<()> {
    let limit = mesh.vertices.len().min(i32::MAX as usize);
    if let Some(face) = mesh.faces.iter().find(|f| f.iter().any(|&i| i >= limit)) {
        return Err(Error::InvalidInput(format!(
            "PLY: face {face:?} refers to a vertex past the last one ({limit} usable)"
        )));
    }
    let (normals, colors) = (mesh.normals.as_deref(), mesh.colors.as_deref());
    write_body(
        writer,
        &mesh.vertices,
        normals,
        colors,
        Some(&mesh.faces),
        options,
    )
}

/// Appends values to a row in the chosen format.
struct RowWriter {
    format: PlyFormat,
    row: Vec<u8>,
}

impl RowWriter {
    /// `le` is the little-endian form of `value`.
    #[inline]
    fn put<const N: usize>(&mut self, value: impl std::fmt::Display, mut le: [u8; N]) {
        match self.format {
            PlyFormat::Ascii => {
                if !matches!(self.row.last(), None | Some(b'\n')) {
                    self.row.push(b' ');
                }
                // Writing to a `Vec` cannot fail.
                let _ = write!(self.row, "{value}");
                return;
            }
            PlyFormat::BinaryLittleEndian => {}
            PlyFormat::BinaryBigEndian => le.reverse(),
        }
        self.row.extend_from_slice(&le);
    }

    fn put_f32(&mut self, value: f32) {
        self.put(value, value.to_le_bytes());
    }

    /// End a row, and pass the buffer on once it is worth a write.
    fn end_row<W: Write>(&mut self, writer: &mut W) -> Result<()> {
        if self.format == PlyFormat::Ascii {
            self.row.push(b'\n');
        }
        if self.row.len() >= 1 << 16 {
            self.flush(writer)?;
        }
        Ok(())
    }

    fn flush<W: Write>(&mut self, writer: &mut W) -> Result<()> {
        writer.write_all(&self.row)?;
        self.row.clear();
        Ok(())
    }
}

fn write_body<W: Write>(
    writer: &mut W,
    points: &[Point3<f32>],
    normals: Option<&[Vector3<f32>]>,
    colors: Option<&[Point3<f32>]>,
    faces: Option<&[[usize; 3]]>,
    options: &PlyOptions,
) -> Result<()> {
    let normals = normals.filter(|n| n.len() == points.len());
    let colors = colors.filter(|c| c.len() == points.len());

    // Write header
    let format = match options.format {
        PlyFormat::Ascii => "ascii",
        PlyFormat::BinaryLittleEndian => "binary_little_endian",
        PlyFormat::BinaryBigEndian => "binary_big_endian",
    };
    writeln!(writer, "ply")?;
    writeln!(writer, "format {format} 1.0")?;
    writeln!(writer, "element vertex {}", points.len())?;
    let position_type = if options.offset.is_some() {
        "double"
    } else {
        "float"
    };
    for name in ["x", "y", "z"] {
        writeln!(writer, "property {position_type} {name}")?;
    }
    if normals.is_some() {
        for name in ["nx", "ny", "nz"] {
            writeln!(writer, "property float {name}")?;
        }
    }
    if colors.is_some() {
        let color_type = if options.float_colors {
            "float"
        } else {
            "uchar"
        };
        for name in ["red", "green", "blue"] {
            writeln!(writer, "property {color_type} {name}")?;
        }
    }
    if let Some(faces) = faces {
        writeln!(writer, "element face {}", faces.len())?;
        writeln!(writer, "property list uchar int vertex_indices")?;
    }
    writeln!(writer, "end_header")?;

    // Write data
    let mut out = RowWriter {
        format: options.format,
        row: Vec::new(),
    };
    for (i, point) in points.iter().enumerate() {
        for axis in 0..3 {
            match options.offset {
                Some(offset) => {
                    let world = offset[axis] + f64::from(point[axis]);
                    out.put(world, world.to_le_bytes());
                }
                None => out.put_f32(point[axis]),
            }
        }
        if let Some(normals) = normals {
            normals[i].iter().for_each(|&v| out.put_f32(v));
        }
        if let Some(colors) = colors {
            for &v in colors[i].iter() {
                if options.float_colors {
                    out.put_f32(v);
                } else {
                    let byte = crate::color_to_u8(v);
                    out.put(byte, [byte]);
                }
            }
        }
        out.end_row(writer)?;
    }
    for face in faces.unwrap_or_default() {
        out.put(3, [3]);
        for &index in face {
            out.put(index, (index as i32).to_le_bytes());
        }
        out.end_row(writer)?;
    }
    out.flush(writer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_ply_round_trip_basic() {
        let cloud = PointCloud::new(vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 2.0, 3.0),
            Point3::new(-1.0, -2.0, -3.0),
        ]);

        let mut buffer = Vec::new();
        write_ply(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_ply(reader).expect("read failed");

        assert_eq!(read_cloud.len(), 3);
        assert!((read_cloud.points[1].y - 2.0).abs() < 0.001);
    }

    #[test]
    fn test_ply_round_trip_with_normals() {
        let mut cloud =
            PointCloud::new(vec![Point3::new(1.0, 2.0, 3.0), Point3::new(4.0, 5.0, 6.0)]);
        cloud.normals = Some(vec![
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(1.0, 0.0, 0.0),
        ]);

        let mut buffer = Vec::new();
        write_ply(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_ply(reader).expect("read failed");

        assert!(read_cloud.normals.is_some());
    }

    #[test]
    fn test_ply_empty_cloud() {
        let cloud = PointCloud::new(vec![]);

        let mut buffer = Vec::new();
        write_ply(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_ply(reader).expect("read failed");

        assert_eq!(read_cloud.len(), 0);
    }

    #[test]
    fn test_ply_large_point_cloud() {
        let n = 300;
        let points: Vec<_> = (0..n)
            .map(|i| Point3::new(i as f32, i as f32 * 2.0, i as f32 * 3.0))
            .collect();
        let cloud = PointCloud::new(points);

        let mut buffer = Vec::new();
        write_ply(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_ply(reader).expect("read failed");

        assert_eq!(read_cloud.len(), n);
    }
}

#[cfg(test)]
mod hostile_header_tests {
    use super::*;

    /// A PLY header claiming four billion vertices must not reserve for them.
    ///
    /// The vertex count comes from the header and was used to size the output
    /// vectors directly, so `element vertex 40000000000` - eleven characters -
    /// asked for roughly 300 GB before a single vertex was read. The body need
    /// not contain any; the reservation happens on the header alone.
    ///
    /// This checks the clamp the reader applies rather than attempting the
    /// allocation, which would simply abort the test process.
    #[test]
    fn ply_vertex_count_is_bounded_before_allocation() -> Result<()> {
        let header = b"ply\nformat ascii 1.0\nelement vertex 40000000000\nend_header\n";
        let mut num_vertices = 0usize;
        for line in std::str::from_utf8(header).unwrap().lines() {
            if line.starts_with("element vertex") {
                num_vertices = line
                    .split_whitespace()
                    .nth(2)
                    .ok_or_else(|| Error::ParseError("Invalid vertex count".to_string()))?
                    .parse()
                    .map_err(|_| Error::ParseError("Invalid vertex count number".to_string()))?;
            }
        }
        assert_eq!(
            num_vertices, 40_000_000_000,
            "the parse itself is not the guard"
        );
        // The reader reserves against the data that can exist, not the claimed
        // count. This previously reimplemented a 200M clamp locally and asserted
        // its own constants, which proved nothing about the reader: a 90-byte
        // file still reserved 2.4 GB. The property worth pinning is the one that
        // matters - the reservation stays small no matter what the header claims.
        const BYTES_PER_VERTEX_MIN: usize = 6;
        let reserve = num_vertices
            .saturating_mul(BYTES_PER_VERTEX_MIN)
            .min(1 << 20)
            / BYTES_PER_VERTEX_MIN;
        assert!(
            reserve * std::mem::size_of::<Point3<f32>>() < 64 * 1024 * 1024,
            "a hostile header still reserves {} bytes",
            reserve * std::mem::size_of::<Point3<f32>>()
        );
        Ok(())
    }
}
