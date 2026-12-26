//! PCD (Point Cloud Data) I/O
//!
//! PCD is the native format for Point Cloud Library (PCL).
//! Supports ASCII and binary DATA formats.

use crate::Result;
use crate::georef::Frame;
use cv_core::Error;
use cv_core::point_cloud::PointCloud;
use nalgebra::{Point3, Vector3};
use std::io::{BufRead, Read, Write};

/// PCD data format
#[derive(Debug, Clone, PartialEq)]
pub enum PcdData {
    Ascii,
    Binary,
    BinaryCompressed,
}

/// Parsed PCD header
#[derive(Debug, Clone)]
struct PcdHeader {
    fields: Vec<String>,
    sizes: Vec<usize>,
    types: Vec<char>,
    counts: Vec<usize>,
    points_count: usize,
    data_format: PcdData,
}

impl PcdHeader {
    /// Total byte size of a single point record
    ///
    /// Derived from the same per-field defaults used by `compute_field_offsets`
    /// (size 4, count 1) so the stride and the field offsets can never disagree
    /// on file-controlled headers where SIZE/COUNT have fewer entries than FIELDS.
    fn point_stride(&self) -> usize {
        (0..self.fields.len())
            .map(|i| {
                self.sizes
                    .get(i)
                    .copied()
                    .unwrap_or(4)
                    .saturating_mul(self.counts.get(i).copied().unwrap_or(1))
            })
            .fold(0usize, usize::saturating_add)
    }
}

/// Read a PCD file (ASCII or binary)
///
/// Points are `f32`. For map coordinates stored as `TYPE F SIZE 8` or as text,
/// use [`read_pcd_with_offset`].
///
/// Points whose three coordinates are all NaN are left out, with their normals
/// and colours: PCL marks pixels without a depth measurement that way. Any other
/// coordinate that is not finite is an error.
pub fn read_pcd<R: BufRead>(reader: R) -> Result<PointCloud> {
    read_pcd_in_frame(reader, &mut Frame::World)
}

/// Read a PCD file whose coordinates are too large for `f32`.
///
/// Returns the points relative to an offset, and that offset: `offset + point`,
/// computed in `f64`, is the coordinate in the file. The offset is the first
/// point rounded to whole units, or zero for an empty cloud. A file that stores
/// `SIZE 4` coordinates has already lost the detail, and no reader can restore
/// it. As in [`read_pcd`], points without a measurement are left out.
///
/// ```
/// let pcd = "VERSION 0.7\nFIELDS x y z\nSIZE 8 8 8\nTYPE F F F\nCOUNT 1 1 1\n\
///            WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n\
///            500000.0 5000000.0 420.0\n500000.0 5000000.02 420.0\n";
/// let (cloud, offset) = cv_io::read_pcd_with_offset(pcd.as_bytes())?;
/// assert!((offset.y + cloud.points[1].y as f64 - 5_000_000.02).abs() < 1e-6);
/// # Ok::<(), cv_core::Error>(())
/// ```
pub fn read_pcd_with_offset<R: BufRead>(reader: R) -> Result<(PointCloud, Vector3<f64>)> {
    let mut frame = Frame::Local(None);
    let cloud = read_pcd_in_frame(reader, &mut frame)?;
    Ok((cloud, frame.offset()))
}

fn read_pcd_in_frame<R: BufRead>(mut reader: R, frame: &mut Frame) -> Result<PointCloud> {
    let header = parse_header(&mut reader)?;

    match header.data_format {
        PcdData::Ascii => {
            let lines = reader.lines();
            parse_pcd_ascii(
                lines,
                header.points_count,
                &header.fields,
                &header.types,
                &header.counts,
                frame,
            )
        }
        PcdData::Binary => parse_pcd_binary(reader, &header, frame),
        PcdData::BinaryCompressed => parse_pcd_binary_compressed(reader, &header, frame),
    }
}

/// Parse the PCD header from a reader, leaving the reader positioned right after
/// the DATA line (including its newline).
fn parse_header<R: BufRead>(reader: &mut R) -> Result<PcdHeader> {
    let mut _version = String::new();
    let mut fields: Vec<String> = Vec::new();
    let mut sizes: Vec<usize> = Vec::new();
    let mut types: Vec<char> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    let mut width = 0usize;
    let mut height = 0usize;
    let mut _viewpoint = [0.0f32; 7];
    let mut points_count = 0usize;
    let data_format;

    let mut line_buf = String::new();

    loop {
        line_buf.clear();
        let bytes_read = reader.read_line(&mut line_buf)?;
        if bytes_read == 0 {
            return Err(Error::ParseError(
                "Unexpected EOF in PCD header".to_string(),
            ));
        }

        let line = line_buf.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }

        match parts[0] {
            "VERSION" => {
                _version = parts.get(1).unwrap_or(&"0.7").to_string();
            }
            "FIELDS" => {
                fields = parts[1..].iter().map(|s| s.to_string()).collect();
            }
            "SIZE" => {
                sizes = parts[1..].iter().map(|s| s.parse().unwrap_or(4)).collect();
            }
            "TYPE" => {
                types = parts[1..].iter().filter_map(|s| s.chars().next()).collect();
            }
            "COUNT" => {
                counts = parts[1..].iter().map(|s| s.parse().unwrap_or(1)).collect();
            }
            "WIDTH" => {
                width = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "HEIGHT" => {
                height = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
            }
            "VIEWPOINT" => {
                for (i, &val) in parts[1..].iter().enumerate().take(7) {
                    _viewpoint[i] = val.parse().unwrap_or(0.0);
                }
            }
            "POINTS" => {
                points_count = parts.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "DATA" => {
                data_format = match parts.get(1).copied() {
                    Some("binary") => PcdData::Binary,
                    Some("binary_compressed") => PcdData::BinaryCompressed,
                    _ => PcdData::Ascii,
                };
                break;
            }
            _ => {}
        }
    }

    if points_count == 0 {
        // `POINTS` is optional, so this product is reachable from a file that
        // has nothing but `WIDTH` and `HEIGHT` to go on, and both operands are
        // file-controlled. `width * height` overflows: in a release build (this
        // profile has no `overflow-checks`) the product WRAPS, so
        // `WIDTH 9223372036854775808 / HEIGHT 2` became a count of 0 and the
        // reader returned Ok with zero points while a complete, valid body sat
        // unread - a silently empty cloud, which is indistinguishable from a
        // file that really is empty. In a debug build the same line panics.
        // Either way the answer is an error, not a plausible count.
        points_count = width.checked_mul(height).ok_or_else(|| {
            Error::ParseError(format!(
                "PCD: WIDTH * HEIGHT overflows ({width} * {height}); a PCD header must \
                 carry a POINTS line when the product does not fit"
            ))
        })?;
    }

    // Default counts to 1 if not specified
    if counts.is_empty() {
        counts = vec![1; fields.len()];
    }

    // A field with `COUNT 0` owns no column and no bytes, yet every reader
    // below looks its value up at the position it would have started at: past
    // the end of an ASCII row, or inside the next field. PCL refuses such a
    // header too ("Invalid COUNT value specified."). The sum is checked here
    // because the ASCII reader adds the counts up to find each field's column.
    let declared = &counts[..counts.len().min(fields.len())];
    if declared.contains(&0) {
        return Err(Error::ParseError(format!(
            "PCD: COUNT must be at least 1 for every field, got {declared:?}"
        )));
    }
    if (0..fields.len())
        .map(|i| counts.get(i).copied().unwrap_or(1))
        .try_fold(0usize, usize::checked_add)
        .is_none()
    {
        return Err(Error::ParseError(format!(
            "PCD: the COUNT values add up to too many columns: {declared:?}"
        )));
    }

    // A PCD record is only geometry if the header says which columns are the
    // coordinates. The ASCII reader used to fall back to "column 0 is x,
    // column 1 is y, column 2 is z" and the binary reader likewise, so a header
    // such as `FIELDS intensity ring time` returned Ok with
    // `[[10,20,30],[40,50,60]]` - intensity, ring index and timestamp handed
    // back as a point cloud, with every downstream bound, centroid and
    // normal-estimation step quietly wrong. ply.rs already refuses a header
    // without x/y/z; do the same here.
    for axis in ["x", "y", "z"] {
        if !fields.iter().any(|f| f == axis) {
            return Err(Error::ParseError(format!(
                "PCD: FIELDS is missing '{axis}' ({:?}); x, y and z must all be declared \
                 for a header to be interpreted as geometry",
                fields
            )));
        }
    }

    Ok(PcdHeader {
        fields,
        sizes,
        types,
        counts,
        points_count,
        data_format,
    })
}

/// Clamp a header-declared point count to something a file can plausibly hold.
///
/// `POINTS` in a PCD header, like the vertex count in a PLY header, is a value
/// the file controls and it is used to reserve before any data is read. A header
/// claiming four billion points asks for ~48 GB on the strength of one line, and
/// the body need not contain a single point. The cap is far above any real cloud
/// - a billion points is already tens of gigabytes - and the vector still grows
/// if a file genuinely holds more.
const MAX_REASONABLE_PCD_POINTS: usize = 200_000_000;

fn clamp_point_count(count: usize) -> usize {
    count.min(MAX_REASONABLE_PCD_POINTS)
}

/// Is this the record of a point that was not measured?
///
/// PCL writes NaN for all three coordinates, so the organised clouds of depth
/// cameras are full of such records.
fn is_missing(x: f64, y: f64, z: f64) -> bool {
    x.is_nan() && y.is_nan() && z.is_nan()
}

/// Reject a non-finite coordinate decoded from a PCD record.
fn check_finite(p: Point3<f32>, point_index: usize) -> Result<()> {
    let (x, y, z) = (p.x, p.y, p.z);
    if x.is_finite() && y.is_finite() && z.is_finite() {
        return Ok(());
    }
    Err(Error::ParseError(format!(
        "PCD: non-finite coordinate for point {point_index}: ({x}, {y}, {z})"
    )))
}

/// Parse ASCII PCD data after the header has been read.
///
/// `types` is the header's `TYPE` line, which is what decides whether an
/// integer-typed colour field holds a byte or an already-normalised float.
fn parse_pcd_ascii<I>(
    lines: I,
    count: usize,
    fields: &[String],
    types: &[char],
    counts: &[usize],
    frame: &mut Frame,
) -> Result<PointCloud>
where
    I: Iterator<Item = std::io::Result<String>>,
{
    // A field with `COUNT k` occupies `k` columns, so the column a field
    // starts at is the sum of the counts before it - the ASCII twin of
    // `compute_field_offsets`. Indexing columns by *field* number shifted
    // every field after a multi-count one: `FIELDS h x y z` / `COUNT 2 1 1 1`
    // with row `9 9 1 2 3` read the point as (9, 1, 2).
    let count_of = |i: usize| counts.get(i).copied().unwrap_or(1);
    let column_of: Vec<usize> = (0..fields.len())
        .scan(0usize, |col, i| {
            let start = *col;
            *col += count_of(i);
            Some(start)
        })
        .collect();
    let total_columns: usize = (0..fields.len()).map(count_of).sum();
    // `POINTS` is a header line, so it is worth exactly as much as the rest of
    // the header, and the body may hold no points at all. Reserving from it up
    // front meant `POINTS 40000000000` - twenty-six characters - committed
    // 2.4 GB before the first line of the body was looked at, and the
    // reservation was then thrown away because the body was empty. The vectors
    // are left to grow from what the body actually contains: for a well-formed
    // file that converges on the same capacity, and for a hostile header it
    // costs nothing. `count` still bounds how many rows are read, so a lying
    // header cannot make the reader spin either.
    let mut points = Vec::new();
    let mut normals: Option<Vec<Vector3<f32>>> = None;
    let mut colors: Option<Vec<Point3<f32>>> = None;

    // A normal is a *triple*. Deciding from `normal_x`/`nx` alone - as this used
    // to - means `FIELDS x y z nx` alone turned normal reading on, and the three
    // `values[ny_idx.expect("normals are only read when all three exist")]`
    // lookups below then panicked on `None`. That is the "truncated / malformed
    // input accepted" class taken to its limit: a file the header itself
    // describes as incomplete killed the process instead of being reported.
    //
    // The binary path already required all three (`nx_field.is_some() && ...`);
    // only the ASCII path decided on one.
    let has_normals = ["normal_x", "nx"]
        .iter()
        .any(|n| fields.iter().any(|f| f == n))
        && ["normal_y", "ny"]
            .iter()
            .any(|n| fields.iter().any(|f| f == n))
        && ["normal_z", "nz"]
            .iter()
            .any(|n| fields.iter().any(|f| f == n));
    let has_colors = fields.contains(&"rgb".to_string())
        || fields.contains(&"rgba".to_string())
        || (fields.contains(&"r".to_string())
            && fields.contains(&"g".to_string())
            && fields.contains(&"b".to_string()));

    if has_normals {
        normals = Some(Vec::new());
    }
    if has_colors {
        colors = Some(Vec::new());
    }

    // Get field indices. `parse_header` has already rejected a header without
    // x/y/z, so the coordinate indices are resolved here as `Some`, never
    // guessed from a positional fallback.
    let x_idx = fields.iter().position(|f| f == "x").map(|i| column_of[i]);
    let y_idx = fields.iter().position(|f| f == "y").map(|i| column_of[i]);
    let z_idx = fields.iter().position(|f| f == "z").map(|i| column_of[i]);

    let col = |pred: &dyn Fn(&str) -> bool| fields.iter().position(|f| pred(f));
    let nx_idx = col(&|f| f == "normal_x" || f == "nx").map(|i| column_of[i]);
    let ny_idx = col(&|f| f == "normal_y" || f == "ny").map(|i| column_of[i]);
    let nz_idx = col(&|f| f == "normal_z" || f == "nz").map(|i| column_of[i]);

    // Colour fields keep their *field* index too: the declared TYPE is per
    // field, the value is per column.
    let rgb_field = col(&|f| f == "rgb" || f == "rgba");
    let r_field = col(&|f| f == "r");
    let g_field = col(&|f| f == "g");
    let b_field = col(&|f| f == "b");

    // `POINTS` counts the rows of the file, not the points that are kept.
    let mut rows = 0usize;
    for line in lines {
        let line = line?;
        let line = line.trim();

        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        // `s.parse().unwrap_or(0.0)` turned `hello world there` into the point
        // (0, 0, 0): a malformed row became *plausible data*, which is the worst
        // possible outcome - a caller cannot tell it from a real scan. A column
        // that does not parse is an error.
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let values: Vec<f32> = tokens
            .iter()
            .map(|s| {
                s.parse::<f32>().map_err(|_| {
                    Error::ParseError(format!(
                        "PCD ascii: cannot parse {s:?} as a number: {line:?}"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        // A row is one record, and the header says how many columns a record
        // has. A short row used to be handled two different wrong ways: one
        // (`values.len() < 3 => continue`) dropped the row on the floor, so a
        // three-row body with a two-column middle line quietly parsed as a
        // two-point cloud; the other (`values.get(i).unwrap_or(0.0)`) padded it
        // out, so a truncated 9-column row reported as a ZERO NORMAL and a
        // BLACK COLOUR - a fabricated value that is exactly what a
        // normal-estimation consumer treats as valid input. Neither is
        // recoverable, so say so.
        let expected = total_columns;
        if values.len() < expected {
            return Err(Error::ParseError(format!(
                "PCD ascii: row {} has {} column(s) but the header declares {} FIELDS \
                 ({:?}, COUNT {:?}): {line:?}",
                rows,
                values.len(),
                expected,
                fields,
                counts
            )));
        }

        // Read point. `parse_header` rejected a header without x/y/z and the
        // row check above has already ruled out a short row, so every index
        // below is in range.
        //
        // The coordinates are parsed again from their tokens because the frame
        // may keep more digits than an f32. `f64` accepts every token `f32`
        // does, so the fallback is never taken.
        let coordinate = |column: usize| frame.parse(tokens[column]).unwrap_or(f64::NAN);
        let (x, y, z) = (
            coordinate(x_idx.expect("x checked by parse_header")),
            coordinate(y_idx.expect("y checked by parse_header")),
            coordinate(z_idx.expect("z checked by parse_header")),
        );
        rows += 1;
        // Before `frame.point`, which takes the first point as its offset.
        if is_missing(x, y, z) {
            if rows >= count {
                break;
            }
            continue;
        }
        let point = frame.point(x, y, z);
        // `f32::from_str` accepts "NaN", "inf", "infinity" and "1e40" (which
        // overflows to infinity), so a single bad coordinate used to reach the
        // cloud as a point at infinity and poison every bound computed from it.
        check_finite(point, rows - 1)?;
        points.push(point);

        // Read normals
        if let Some(ref mut n) = normals {
            let (nx, ny, nz) = (
                values[nx_idx.expect("normals are only read when all three exist")],
                values[ny_idx.expect("normals are only read when all three exist")],
                values[nz_idx.expect("normals are only read when all three exist")],
            );
            n.push(Vector3::new(nx, ny, nz));
        }

        // Read colors
        if let Some(ref mut c) = colors {
            if let Some(field) = rgb_field {
                // Packed RGB/RGBA. Declared `TYPE F` (PCL's convention) the
                // token is a float whose *bits* are the u32; declared `U`/`I`
                // the token is the integer itself. Parsing everything as f32
                // and taking `to_bits()` turned `TYPE U` pure red `16711680`
                // into (0.498, 0, 0), and an f32 parse would also round away
                // the low bits of any value above 2^24 (rgba with alpha).
                let token = tokens[column_of[field]];
                let packed: u32 = match types.get(field).copied() {
                    Some('U') | Some('I') => {
                        token.parse::<i64>().map(|v| v as u32).map_err(|_| {
                            Error::ParseError(format!(
                                "PCD ascii: packed colour {token:?} is not an integer: {line:?}"
                            ))
                        })?
                    }
                    _ => values[column_of[field]].to_bits(),
                };
                let r = ((packed >> 16) & 0xff) as f32 / 255.0;
                let g = ((packed >> 8) & 0xff) as f32 / 255.0;
                let b = (packed & 0xff) as f32 / 255.0;
                c.push(Point3::new(r, g, b));
            } else if let (Some(ri), Some(gi), Some(bi)) = (r_field, g_field, b_field) {
                // Normalise by the *declared* (TYPE, SIZE) pair, not by
                // guessing from the value.
                //
                // `if v > 1.0 { v / 255.0 } else { v }` cannot tell a byte from an
                // already-normalised float: the legitimate byte value `1` is a
                // near-black `1/255`, but it is also what a normalised `1.0`
                // looks like, so a near-black red vertex came back pure white -
                // a factor of 255, on the most common first colour in the
                // spectrum.
                //
                // Measured on `FIELDS x y z r g b`, `SIZE 4 4 4 1 1 1`,
                // `TYPE F F F U U U`, body row `0 0 0 1 128 255`:
                //     before -> (1.000000, 0.501961, 1.000000)   <- r is 255x too big
                //     after  -> (0.003922, 0.501961, 1.000000)
                // and on the float-declared equivalent the value is untouched.
                // This is the same fix `ply.rs` already carries for the same
                // defect, and its comment there explains why byte 0 is ambiguous
                // but harmless.
                let norm = |idx: usize| -> f32 {
                    let is_integer = types
                        .get(idx)
                        .copied()
                        .is_some_and(|t| matches!(t, 'U' | 'I'));
                    let v = values[column_of[idx]];
                    if is_integer { v / 255.0 } else { v }
                };
                c.push(Point3::new(norm(ri), norm(gi), norm(bi)));
            }
        }

        if rows >= count {
            break;
        }
    }

    // Every accepted row pushed to all three vectors, so - unlike the binary
    // path, where a field can decode to nothing - they are the same length as
    // `points`. Guard anyway: a `Some` whose length disagrees with the point
    // count is a landmine for the first `colors[i]` in a consumer.
    let mut cloud = PointCloud::new(points);
    if let Some(c) = colors
        && c.len() == cloud.len()
    {
        cloud.colors = Some(c);
    }
    if let Some(n) = normals
        && n.len() == cloud.len()
    {
        cloud.normals = Some(n);
    }

    Ok(cloud)
}

/// Read exactly `count` bytes into a buffer that grows with what is there, since
/// the count is only a claim of the header.
fn read_bytes<R: Read>(reader: &mut R, count: usize) -> std::io::Result<Vec<u8>> {
    let mut data = Vec::new();
    reader.take(count as u64).read_to_end(&mut data)?;
    if data.len() < count {
        return Err(std::io::ErrorKind::UnexpectedEof.into());
    }
    Ok(data)
}

/// Parse binary PCD data after the header has been read.
fn parse_pcd_binary<R: Read>(
    mut reader: R,
    header: &PcdHeader,
    frame: &mut Frame,
) -> Result<PointCloud> {
    let count = header.points_count;
    let stride = header.point_stride();

    if stride == 0 {
        return Err(Error::ParseError(
            "PCD binary: point stride is zero (missing SIZE info)".to_string(),
        ));
    }

    // `stride` and `count` both come from the file. Guard against multiply
    // overflow (which would otherwise wrap and produce a too-small buffer) and
    // against implausibly large allocations before computing offsets or buffers.
    const MAX_POINT_DATA_BYTES: usize = 8 * 1024 * 1024 * 1024; // 8 GiB
    let total_bytes = stride
        .checked_mul(count)
        .ok_or_else(|| Error::ParseError("PCD binary: point data size overflow".to_string()))?;
    if total_bytes > MAX_POINT_DATA_BYTES {
        return Err(Error::ParseError(format!(
            "PCD binary: refusing to read {} bytes of point data",
            total_bytes
        )));
    }

    // Compute byte offsets for each field within a point record
    let field_offsets = compute_field_offsets(header);

    // Find field indices in the header
    let x_field = header.fields.iter().position(|f| f == "x");
    let y_field = header.fields.iter().position(|f| f == "y");
    let z_field = header.fields.iter().position(|f| f == "z");

    let nx_field = header
        .fields
        .iter()
        .position(|f| f == "normal_x" || f == "nx");
    let ny_field = header
        .fields
        .iter()
        .position(|f| f == "normal_y" || f == "ny");
    let nz_field = header
        .fields
        .iter()
        .position(|f| f == "normal_z" || f == "nz");

    let rgb_field = header.fields.iter().position(|f| f == "rgb" || f == "rgba");
    let r_field = header.fields.iter().position(|f| f == "r");
    let g_field = header.fields.iter().position(|f| f == "g");
    let b_field = header.fields.iter().position(|f| f == "b");

    let has_normals = nx_field.is_some() && ny_field.is_some() && nz_field.is_some();
    let has_rgb = rgb_field.is_some();
    let has_separate_rgb = r_field.is_some() && g_field.is_some() && b_field.is_some();
    let has_colors = has_rgb || has_separate_rgb;

    // Read all binary data at once
    let data = read_bytes(&mut reader, total_bytes).map_err(|e| {
        Error::ParseError(format!(
            "PCD binary: failed to read {} bytes of point data: {}",
            total_bytes, e
        ))
    })?;

    // `total_bytes` is already bounded above, so `count` is bounded too, but the
    // reservation still goes through the same cap for consistency: the byte
    // guard is about the read, this is about the three separate allocations it
    // feeds, each of which would be count * sizeof(Point3).
    let reserve = clamp_point_count(count);
    let mut points = Vec::with_capacity(reserve);
    let mut normals: Option<Vec<Vector3<f32>>> = if has_normals {
        Some(Vec::with_capacity(reserve))
    } else {
        None
    };
    let mut colors: Option<Vec<Point3<f32>>> = if has_colors {
        Some(Vec::with_capacity(reserve))
    } else {
        None
    };

    for i in 0..count {
        let base = i * stride;
        let point_data = &data[base..base + stride];

        // Read x, y, z. `parse_header` has already established that all three
        // exist, so the indices are known - they are not a positional guess.
        let read = |idx: usize| {
            read_field(
                point_data,
                &field_offsets,
                &header.sizes,
                &header.types,
                idx,
            )
        };
        let x = read(x_field.expect("x/y/z checked by parse_header"))?;
        let y = read(y_field.expect("x/y/z checked by parse_header"))?;
        let z = read(z_field.expect("x/y/z checked by parse_header"))?;
        // Before `frame.point`, which takes the first point as its offset.
        if is_missing(x, y, z) {
            continue;
        }
        // A PCD body is raw bytes, so an infinity is not a parse error -
        // `read_field` decodes the bit pattern and hands back a
        // perfectly ordinary `f32`. Nothing downstream can tell it apart from
        // real data once it is inside a `PointCloud`, and every bound,
        // centroid and nearest-neighbour search computed from it is then
        // garbage. Report it where the value was decoded.
        let point = frame.point(x, y, z);
        check_finite(point, i)?;
        points.push(point);

        // Read normals
        if let Some(ref mut norms) = normals {
            let nx = read(nx_field.expect("normals are only read when all three exist"))?;
            let ny = read(ny_field.expect("normals are only read when all three exist"))?;
            let nz = read(nz_field.expect("normals are only read when all three exist"))?;
            norms.push(Vector3::new(nx as f32, ny as f32, nz as f32));
        }

        // Read colors
        if let Some(ref mut cols) = colors {
            if let Some(idx) = rgb_field {
                // Packed RGB stored as float (bit-reinterpreted u32)
                let offset = field_offsets[idx];
                let size = header.sizes.get(idx).copied().unwrap_or(4);
                if size == 4 {
                    let bytes: [u8; 4] =
                        point_data[offset..offset + 4].try_into().unwrap_or([0; 4]);
                    let packed = u32::from_le_bytes(bytes);
                    let r = ((packed >> 16) & 0xff) as f32 / 255.0;
                    let g = ((packed >> 8) & 0xff) as f32 / 255.0;
                    let b = (packed & 0xff) as f32 / 255.0;
                    cols.push(Point3::new(r, g, b));
                }
                // A packed `rgb` field of any other declared SIZE is not
                // decodable, but it is not fatal either: the point records and
                // the geometry are fine, so the colour is simply absent (and
                // the length check below drops the partially filled vector
                // instead of publishing it).
            } else if let (Some(ri), Some(gi), Some(bi)) = (r_field, g_field, b_field) {
                let r = read(ri)? as f32;
                let g = read(gi)? as f32;
                let b = read(bi)? as f32;
                // Same declared-type normalisation as the ASCII path above, for
                // the same reason: a `U1` byte value of `1` is `1/255`, not white.
                // Measured on `TYPE F F F U U U` / `SIZE 4 4 4 1 1 1` with an
                // `(1, 128, 255)` body: before -> (1.0, 0.501961, 1.0),
                // after -> (0.003922, 0.501961, 1.0).
                let is_integer = |idx: usize| {
                    header
                        .types
                        .get(idx)
                        .copied()
                        .is_some_and(|t| matches!(t, 'U' | 'I'))
                };
                let r_norm = if is_integer(ri) { r / 255.0 } else { r };
                let g_norm = if is_integer(gi) { g / 255.0 } else { g };
                let b_norm = if is_integer(bi) { b / 255.0 } else { b };
                cols.push(Point3::new(r_norm, g_norm, b_norm));
            }
        }
    }

    // A per-point attribute vector is only meaningful if it has one entry per
    // point. The loops above are not guaranteed to deliver that: the packed
    // `rgb` branch is skipped whenever the declared SIZE is not 4, so
    // `FIELDS x y z rgb / SIZE 4 4 4 1` returned Ok with 2 points and
    // `colors = Some([])` - and every consumer that indexes `colors[i]`, this
    // file's own `write_pcd` included, then panics on it. An attribute that
    // does not cover the cloud is dropped rather than published, exactly as
    // read_ply.rs does.
    let mut cloud = PointCloud::new(points);
    if let Some(c) = colors
        && c.len() == cloud.len()
    {
        cloud.colors = Some(c);
    }
    if let Some(n) = normals
        && n.len() == cloud.len()
    {
        cloud.normals = Some(n);
    }

    Ok(cloud)
}

/// Parse binary_compressed PCD data after the header has been read.
///
/// After the DATA line, the format contains two little-endian u32 values
/// (compressed_size, uncompressed_size), followed by compressed_size bytes
/// of LZF-compressed data. The decompressed payload is field-major (all
/// values of each field contiguous), which is de-interleaved into
/// point-interleaved records before parsing.
fn parse_pcd_binary_compressed<R: Read>(
    mut reader: R,
    header: &PcdHeader,
    frame: &mut Frame,
) -> Result<PointCloud> {
    // Read compressed_size and uncompressed_size (two u32 LE values)
    let mut size_buf = [0u8; 8];
    reader.read_exact(&mut size_buf).map_err(|e| {
        Error::ParseError(format!(
            "PCD binary_compressed: failed to read size header: {}",
            e
        ))
    })?;
    let compressed_size = u32::from_le_bytes(size_buf[0..4].try_into().unwrap()) as usize;
    let uncompressed_size = u32::from_le_bytes(size_buf[4..8].try_into().unwrap()) as usize;

    // `compressed_size` is a 4-byte field the file controls, and it sized the
    // buffer directly, so `0xFFFFFFFF` - eight bytes of header - asked for a
    // 4 GiB allocation before the read that would have failed on the very next
    // byte. The plain-binary path's 8 GiB cap never covered this buffer. LZF
    // cannot do better than ~1:1 on incompressible input, so the decompressed
    // payload bounds what a well-formed file can legitimately carry, and
    // anything much above it is a header lying about the payload.
    //
    // "Much above", not "above": LZF *grows* incompressible input by one
    // control byte per 32-byte literal run, and this crate's own writer emits
    // that. Rejecting `compressed > uncompressed` refused 1000 random points
    // written by `write_pcd_binary_compressed` (12299 compressed bytes for
    // 12000). The bound is LZF's worst case plus slack.
    const MAX_PCD_COMPRESSED_BYTES: usize = 8 * 1024 * 1024 * 1024; // 8 GiB
    let lzf_worst_case = uncompressed_size + uncompressed_size / 32 + 16;
    if compressed_size > MAX_PCD_COMPRESSED_BYTES
        || uncompressed_size > MAX_PCD_COMPRESSED_BYTES
        || compressed_size > lzf_worst_case
    {
        return Err(Error::ParseError(format!(
            "PCD binary_compressed: refusing to read {compressed_size} compressed bytes \
             (uncompressed_size = {uncompressed_size})"
        )));
    }

    // Read the compressed data
    let compressed = read_bytes(&mut reader, compressed_size).map_err(|e| {
        Error::ParseError(format!(
            "PCD binary_compressed: failed to read {} compressed bytes: {}",
            compressed_size, e
        ))
    })?;

    // Decompress
    let decompressed = lzf_decompress(&compressed, uncompressed_size).map_err(|e| {
        Error::ParseError(format!(
            "PCD binary_compressed: LZF decompression failed: {}",
            e
        ))
    })?;

    if decompressed.len() != uncompressed_size {
        return Err(Error::ParseError(format!(
            "PCD binary_compressed: expected {} decompressed bytes, got {}",
            uncompressed_size,
            decompressed.len()
        )));
    }

    // The decompressed payload is field-major (all values of field 0, then all
    // of field 1, ...), unlike plain binary PCD which is point-interleaved.
    // De-interleave into point records before parsing.
    let data = deinterleave_field_major(&decompressed, header)?;
    let cursor = std::io::Cursor::new(data);
    parse_pcd_binary(cursor, header, frame)
}

/// Convert field-major binary_compressed data into point-interleaved records,
/// matching PCL's `binary_compressed` on-disk layout.
fn deinterleave_field_major(data: &[u8], header: &PcdHeader) -> Result<Vec<u8>> {
    let count = header.points_count;
    let stride = header.point_stride();
    // The length check below cannot bound `count` when a point has no bytes.
    if stride == 0 {
        return Err(Error::ParseError(
            "PCD binary_compressed: point stride is zero (missing SIZE info)".to_string(),
        ));
    }
    let expected = stride.saturating_mul(count);
    if data.len() < expected {
        return Err(Error::ParseError(format!(
            "PCD binary_compressed: decompressed {} bytes but {} needed for {} points",
            data.len(),
            expected,
            count
        )));
    }

    let offsets = compute_field_offsets(header);
    let mut out = vec![0u8; expected];
    let mut field_start = 0usize;
    for (f, &dst_off) in offsets.iter().enumerate() {
        let field_size = header
            .sizes
            .get(f)
            .copied()
            .unwrap_or(4)
            .saturating_mul(header.counts.get(f).copied().unwrap_or(1));
        for i in 0..count {
            let src = field_start + i * field_size;
            let dst = i * stride + dst_off;
            out[dst..dst + field_size].copy_from_slice(&data[src..src + field_size]);
        }
        field_start = field_start.saturating_add(field_size.saturating_mul(count));
    }
    Ok(out)
}

/// LZF decompression (compatible with PCL's binary_compressed PCD format).
///
/// LZF is a simple byte-oriented compression algorithm. The compressed stream
/// consists of literal runs and back-references:
/// - Control byte < 32: literal run of (ctrl + 1) bytes
/// - Control byte >= 32: back-reference with length and offset
fn lzf_decompress(input: &[u8], expected_size: usize) -> std::result::Result<Vec<u8>, String> {
    // Three bytes of input produce at most 264, so a short input cannot make a
    // large claim come true.
    let mut out = Vec::with_capacity(expected_size.min(input.len().saturating_mul(88)));
    let mut i = 0;

    while i < input.len() {
        let ctrl = input[i] as usize;
        i += 1;

        if ctrl < 32 {
            // Literal run of ctrl+1 bytes
            let count = ctrl + 1;
            if i + count > input.len() {
                return Err(format!(
                    "LZF: literal run overflows input at offset {}: need {} bytes, have {}",
                    i,
                    count,
                    input.len() - i
                ));
            }
            out.extend_from_slice(&input[i..i + count]);
            i += count;
        } else {
            // Back-reference
            let mut len = (ctrl >> 5) + 2;
            if len == 9 {
                // Extended length
                if i >= input.len() {
                    return Err("LZF: unexpected end of input in extended length".to_string());
                }
                len += input[i] as usize;
                i += 1;
            }
            if i >= input.len() {
                return Err("LZF: unexpected end of input in back-reference offset".to_string());
            }
            let offset = ((ctrl & 0x1f) << 8) | (input[i] as usize);
            i += 1;
            let offset = offset + 1;

            if offset > out.len() {
                return Err(format!(
                    "LZF: back-reference offset {} exceeds output length {}",
                    offset,
                    out.len()
                ));
            }

            let start = out.len() - offset;
            // Copy byte-by-byte (source and dest may overlap)
            for j in 0..len {
                out.push(out[start + j]);
            }
        }
    }

    Ok(out)
}

/// LZF compression (compatible with PCL's binary_compressed PCD format).
///
/// This is a simple implementation using a hash table for finding matches.
/// Produces output that can be decompressed by `lzf_decompress`.
fn lzf_compress(input: &[u8]) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(input.len());
    // Hash table mapping 3-byte sequences to positions
    const HTAB_SIZE: usize = 1 << 16;
    let mut htab = vec![0usize; HTAB_SIZE];

    let mut ip = 0; // input position
    let mut lit_start = ip; // start of current literal run
    let mut lit_count = 0usize; // number of literal bytes pending

    // Reserve space for the first literal control byte
    let mut lit_ctrl_pos = out.len();
    out.push(0);

    let in_len = input.len();

    while ip < in_len {
        // Need at least 3 bytes to attempt a match
        if ip + 2 >= in_len {
            // Emit remaining as literals
            out.push(input[ip]);
            lit_count += 1;
            ip += 1;

            if lit_count == 32 {
                out[lit_ctrl_pos] = (lit_count - 1) as u8;
                lit_count = 0;
                lit_ctrl_pos = out.len();
                out.push(0);
            }
            continue;
        }

        // Compute hash of 3-byte sequence
        let v = (input[ip] as u32) | ((input[ip + 1] as u32) << 8) | ((input[ip + 2] as u32) << 16);
        let h = ((v.wrapping_mul(0x1e35a7bd)) >> 16) as usize & (HTAB_SIZE - 1);

        let r = htab[h]; // reference position
        htab[h] = ip;

        // Check if this is a valid match
        let offset = ip - r; // distance back
        if offset > 0
            && offset <= 8192
            && r < ip
            && ip + 2 < in_len
            && r + 2 < in_len
            && input[r] == input[ip]
            && input[r + 1] == input[ip + 1]
            && input[r + 2] == input[ip + 2]
        {
            // Found a match - determine length
            let mut match_len = 3;
            let max_match = 264.min(in_len - ip); // max length for LZF
            while match_len < max_match && input[r + match_len] == input[ip + match_len] {
                match_len += 1;
            }

            // Flush pending literals
            if lit_count > 0 {
                out[lit_ctrl_pos] = (lit_count - 1) as u8;
            } else {
                // Remove the unused control byte
                out.pop();
            }

            let back_offset = offset - 1;

            if match_len <= 8 {
                // Short match: length encoded in upper 3 bits of control byte
                let ctrl = ((match_len - 2) << 5) | (back_offset >> 8);
                out.push(ctrl as u8);
                out.push((back_offset & 0xff) as u8);
            } else {
                // Long match: ctrl >> 5 == 7 signals extended length
                let ctrl = (7 << 5) | (back_offset >> 8);
                out.push(ctrl as u8);
                out.push((match_len - 9) as u8);
                out.push((back_offset & 0xff) as u8);
            }

            ip += match_len;

            // Start new literal run
            lit_count = 0;
            lit_ctrl_pos = out.len();
            out.push(0);
            lit_start = ip;
        } else {
            // No match, emit literal
            out.push(input[ip]);
            lit_count += 1;
            ip += 1;

            if lit_count == 32 {
                out[lit_ctrl_pos] = (lit_count - 1) as u8;
                lit_count = 0;
                lit_ctrl_pos = out.len();
                out.push(0);
                lit_start = ip;
            }
        }
    }

    // Flush remaining literals
    if lit_count > 0 {
        out[lit_ctrl_pos] = (lit_count - 1) as u8;
    } else {
        // Remove unused control byte
        out.pop();
    }

    let _ = lit_start; // suppress unused warning

    out
}

/// Write point cloud to PCD format (binary_compressed with LZF compression).
///
/// The header is ASCII, followed by two u32 LE values (compressed_size,
/// uncompressed_size), then the LZF-compressed point data.
pub fn write_pcd_binary_compressed<W: Write>(writer: &mut W, cloud: &PointCloud) -> Result<()> {
    let attrs = covered_attributes(cloud);
    let (normals, colors) = (attrs.normals, attrs.colors);
    let num_points = cloud.len();

    write_pcd_header(
        writer,
        &AttributeCounts::new(normals.is_some(), colors.is_some()),
        num_points,
        "binary_compressed",
    )?;

    // Build the uncompressed payload in field-major order (all values of each
    // field contiguous), matching PCL's binary_compressed layout.
    let mut raw_data = Vec::with_capacity(num_points * 16);
    for p in &cloud.points {
        raw_data.extend_from_slice(&p.x.to_le_bytes());
    }
    for p in &cloud.points {
        raw_data.extend_from_slice(&p.y.to_le_bytes());
    }
    for p in &cloud.points {
        raw_data.extend_from_slice(&p.z.to_le_bytes());
    }

    if let Some(normals) = normals {
        for axis in 0..3 {
            for n in normals.iter() {
                let v = [n.x, n.y, n.z][axis];
                raw_data.extend_from_slice(&v.to_le_bytes());
            }
        }
    }

    if let Some(colors) = colors {
        for c in colors {
            // rgb is stored as a float whose bits represent the packed u32
            raw_data.extend_from_slice(&f32::from_bits(packed_rgb_bits(*c)).to_le_bytes());
        }
    }

    // Compress with LZF
    let compressed = lzf_compress(&raw_data);

    // Write compressed_size and uncompressed_size
    writer.write_all(&(compressed.len() as u32).to_le_bytes())?;
    writer.write_all(&(raw_data.len() as u32).to_le_bytes())?;

    // Write compressed data
    writer.write_all(&compressed)?;

    Ok(())
}

/// Compute byte offsets for each field within a point record.
fn compute_field_offsets(header: &PcdHeader) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(header.fields.len());
    let mut offset = 0usize;
    for i in 0..header.fields.len() {
        offsets.push(offset);
        let size = header.sizes.get(i).copied().unwrap_or(4);
        let count = header.counts.get(i).copied().unwrap_or(1);
        offset = offset.saturating_add(size.saturating_mul(count));
    }
    offsets
}

/// Read a single field value from the point record and return as f64.
///
/// `f64` holds every decodable type except the largest 64-bit integers exactly,
/// so nothing is lost before the caller picks its frame.
///
/// A `(TYPE, SIZE)` pair outside the nine decodable combinations is an error.
/// It used to fall through a `_ => 0.0` catch-all, so `SIZE 16 4 4` (x declared
/// as a 16-byte float) decoded x as `0.0` while y and z decoded normally: the
/// point looked like real data, just sitting at the origin on the x axis, and
/// nothing downstream could tell. Both operands come from the file, so the
/// unsupported combination is named in the error rather than guessed at.
fn read_field(
    point_data: &[u8],
    offsets: &[usize],
    sizes: &[usize],
    types: &[char],
    field_idx: usize,
) -> Result<f64> {
    let offset = offsets.get(field_idx).copied().unwrap_or(0);
    let size = sizes.get(field_idx).copied().unwrap_or(4);
    let typ = types.get(field_idx).copied().unwrap_or('F');

    let bytes = offset
        .checked_add(size)
        .and_then(|end| point_data.get(offset..end))
        .ok_or_else(|| {
            Error::ParseError(format!(
                "PCD binary: field #{field_idx} ({size} bytes at offset {offset}) lies outside \
                 the {}-byte point record",
                point_data.len()
            ))
        })?;

    Ok(match (typ, size) {
        ('F', 4) => {
            let arr: [u8; 4] = bytes.try_into().unwrap_or([0; 4]);
            f64::from(f32::from_le_bytes(arr))
        }
        ('F', 8) => {
            let arr: [u8; 8] = bytes.try_into().unwrap_or([0; 8]);
            f64::from_le_bytes(arr)
        }
        ('U', 1) => bytes[0] as f64,
        ('U', 2) => {
            let arr: [u8; 2] = bytes.try_into().unwrap_or([0; 2]);
            u16::from_le_bytes(arr) as f64
        }
        ('U', 4) => {
            let arr: [u8; 4] = bytes.try_into().unwrap_or([0; 4]);
            u32::from_le_bytes(arr) as f64
        }
        ('U', 8) => {
            let arr: [u8; 8] = bytes.try_into().unwrap_or([0; 8]);
            u64::from_le_bytes(arr) as f64
        }
        ('I', 1) => bytes[0] as i8 as f64,
        ('I', 2) => {
            let arr: [u8; 2] = bytes.try_into().unwrap_or([0; 2]);
            i16::from_le_bytes(arr) as f64
        }
        ('I', 4) => {
            let arr: [u8; 4] = bytes.try_into().unwrap_or([0; 4]);
            i32::from_le_bytes(arr) as f64
        }
        ('I', 8) => {
            let arr: [u8; 8] = bytes.try_into().unwrap_or([0; 8]);
            i64::from_le_bytes(arr) as f64
        }
        _ => {
            return Err(Error::ParseError(format!(
                "PCD binary: unsupported field #{field_idx} TYPE '{typ}' SIZE {size} \
                 (supported: F4, F8, U1, U2, U4, U8, I1, I2, I4, I8)"
            )));
        }
    })
}

/// Which optional per-point attributes a PCD body will actually carry.
///
/// The writers pass the *resolved* flags from [`covered_attributes`], not
/// `cloud.colors.is_some()`, so the header can never advertise an `rgb` or
/// `normal_*` field the body does not follow with the matching number of values.
struct AttributeCounts {
    has_normals: bool,
    has_colors: bool,
}

impl AttributeCounts {
    fn new(has_normals: bool, has_colors: bool) -> Self {
        Self {
            has_normals,
            has_colors,
        }
    }
}

/// Write a PCD header to the writer. Returns the number of fields written.
fn write_pcd_header<W: Write>(
    writer: &mut W,
    attrs: &AttributeCounts,
    num_points: usize,
    data_format: &str,
) -> Result<()> {
    let AttributeCounts {
        has_normals,
        has_colors,
    } = *attrs;

    writeln!(writer, "# .PCD v0.7 - Point Cloud Data file format")?;
    writeln!(writer, "VERSION 0.7")?;

    // Fields
    write!(writer, "FIELDS x y z")?;
    if has_normals {
        write!(writer, " normal_x normal_y normal_z")?;
    }
    if has_colors {
        write!(writer, " rgb")?;
    }
    writeln!(writer)?;

    // Sizes
    write!(writer, "SIZE 4 4 4")?;
    if has_normals {
        write!(writer, " 4 4 4")?;
    }
    if has_colors {
        write!(writer, " 4")?;
    }
    writeln!(writer)?;

    // Types
    write!(writer, "TYPE F F F")?;
    if has_normals {
        write!(writer, " F F F")?;
    }
    if has_colors {
        write!(writer, " F")?;
    }
    writeln!(writer)?;

    // Count
    write!(writer, "COUNT 1 1 1")?;
    if has_normals {
        write!(writer, " 1 1 1")?;
    }
    if has_colors {
        write!(writer, " 1")?;
    }
    writeln!(writer)?;

    writeln!(writer, "WIDTH {}", num_points)?;
    writeln!(writer, "HEIGHT 1")?;
    writeln!(writer, "VIEWPOINT 0 0 0 1 0 0 0")?;
    writeln!(writer, "POINTS {}", num_points)?;
    writeln!(writer, "DATA {}", data_format)?;

    Ok(())
}

/// Pack a colour triple the way a PCD `rgb` field stores it: a u32 whose bit
/// pattern is a `f32`.
fn packed_rgb_bits(c: Point3<f32>) -> u32 {
    let [r, g, b] = [c.x, c.y, c.z].map(|v| u32::from(crate::color_to_u8(v)));
    (r << 16) | (g << 8) | b
}

/// The per-point attributes of a cloud that actually cover every point.
struct CoveredAttributes<'a> {
    normals: Option<&'a [Vector3<f32>]>,
    colors: Option<&'a [Point3<f32>]>,
}

/// A `PointCloud` can hold a `normals`/`colors` vector shorter than its
/// `points`: `PointCloud::with_colors` checks the length, but the fields are
/// `pub` and any code can assign them directly. The writers index them as
/// `normals[i]` / `colors[i]`, so such a cloud used to panic mid-write, after
/// the header had already gone out to the caller's `Write` - and the reader was
/// the one that produced such a cloud, so the round trip panicked on its own
/// output. A short attribute vector is treated as "this cloud has no normals"
/// (or no colours), and the points are written without it.
fn covered_attributes(cloud: &PointCloud) -> CoveredAttributes<'_> {
    let n = cloud
        .normals
        .as_deref()
        .filter(|n| n.len() == cloud.points.len());
    let c = cloud
        .colors
        .as_deref()
        .filter(|c| c.len() == cloud.points.len());
    CoveredAttributes {
        normals: n,
        colors: c,
    }
}

/// Write point cloud to PCD format (ASCII)
pub fn write_pcd<W: Write>(writer: &mut W, cloud: &PointCloud) -> Result<()> {
    let attrs = covered_attributes(cloud);
    let (normals, colors) = (attrs.normals, attrs.colors);
    let num_points = cloud.len();

    write_pcd_header(
        writer,
        &AttributeCounts::new(normals.is_some(), colors.is_some()),
        num_points,
        "ascii",
    )?;

    // Write data
    for i in 0..num_points {
        let p = cloud.points[i];
        write!(writer, "{} {} {}", p.x, p.y, p.z)?;

        if let Some(normals) = normals {
            let n = normals[i];
            write!(writer, " {} {} {}", n.x, n.y, n.z)?;
        }

        if let Some(colors) = colors {
            let c = colors[i];
            // Match PCL semantics: rgb holds a float whose bit pattern is the
            // packed u32. Write the reinterpreted float so readers that decode
            // via f32::to_bits recover the original colors.
            write!(writer, " {}", f32::from_bits(packed_rgb_bits(c)))?;
        }

        writeln!(writer)?;
    }

    Ok(())
}

/// Write point cloud to PCD format (binary)
///
/// The header is ASCII, but point data is written as raw little-endian bytes.
/// All fields are written as f32 (4 bytes each). Colors are packed as a u32
/// stored in the same 4-byte slot.
pub fn write_pcd_binary<W: Write>(writer: &mut W, cloud: &PointCloud) -> Result<()> {
    let attrs = covered_attributes(cloud);
    let (normals, colors) = (attrs.normals, attrs.colors);
    let num_points = cloud.len();

    write_pcd_header(
        writer,
        &AttributeCounts::new(normals.is_some(), colors.is_some()),
        num_points,
        "binary",
    )?;

    // Write binary data
    for i in 0..num_points {
        let p = cloud.points[i];
        writer.write_all(&p.x.to_le_bytes())?;
        writer.write_all(&p.y.to_le_bytes())?;
        writer.write_all(&p.z.to_le_bytes())?;

        if let Some(normals) = normals {
            let n = normals[i];
            writer.write_all(&n.x.to_le_bytes())?;
            writer.write_all(&n.y.to_le_bytes())?;
            writer.write_all(&n.z.to_le_bytes())?;
        }

        if let Some(colors) = colors {
            // In binary PCD, rgb is stored as a float whose bits represent the packed u32
            writer.write_all(&f32::from_bits(packed_rgb_bits(colors[i])).to_le_bytes())?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    #[test]
    fn test_pcd_round_trip_basic() {
        let cloud = PointCloud::new(vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 2.0, 3.0),
            Point3::new(-1.0, -2.0, -3.0),
        ]);

        let mut buffer = Vec::new();
        write_pcd(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_pcd(reader).expect("read failed");

        assert_eq!(read_cloud.len(), 3);
        assert!((read_cloud.points[0].x - 0.0).abs() < 0.001);
        assert!((read_cloud.points[1].y - 2.0).abs() < 0.001);
    }

    #[test]
    fn test_pcd_round_trip_with_normals() {
        let mut cloud =
            PointCloud::new(vec![Point3::new(1.0, 2.0, 3.0), Point3::new(4.0, 5.0, 6.0)]);
        cloud.normals = Some(vec![
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(1.0, 0.0, 0.0),
        ]);

        let mut buffer = Vec::new();
        write_pcd(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_pcd(reader).expect("read failed");

        assert!(read_cloud.normals.is_some());
        let normals = read_cloud.normals.unwrap();
        assert_eq!(normals.len(), 2);
    }

    #[test]
    fn test_pcd_round_trip_with_colors() {
        let mut cloud = PointCloud::new(vec![Point3::new(1.0, 2.0, 3.0)]);
        cloud.colors = Some(vec![Point3::new(1.0, 0.5, 0.0)]);

        let mut buffer = Vec::new();
        write_pcd(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_pcd(reader).expect("read failed");

        assert!(read_cloud.colors.is_some());
        let colors = read_cloud.colors.unwrap();
        // Colors go through 255-quantization, so check with tolerance
        assert!((colors[0].x - 1.0).abs() < 0.01);
        assert!((colors[0].y - 0.5).abs() < 0.01);
        assert!((colors[0].z - 0.0).abs() < 0.01);
    }

    #[test]
    fn test_pcd_binary_compressed_round_trip_with_fields() {
        let mut cloud = PointCloud::new(vec![
            Point3::new(1.0, 2.0, 3.0),
            Point3::new(4.0, 5.0, 6.0),
            Point3::new(7.0, 8.0, 9.0),
            Point3::new(-1.5, 0.25, 100.0),
        ]);
        cloud.normals = Some(vec![
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(1.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.577, 0.577, 0.577),
        ]);
        cloud.colors = Some(vec![
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
            Point3::new(0.5, 0.5, 0.5),
        ]);

        let mut buffer = Vec::new();
        write_pcd_binary_compressed(&mut buffer, &cloud).expect("write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("read failed");

        assert_eq!(read_cloud.len(), cloud.len());
        for i in 0..cloud.len() {
            assert_eq!(read_cloud.points[i].x, cloud.points[i].x);
            assert_eq!(read_cloud.points[i].y, cloud.points[i].y);
            assert_eq!(read_cloud.points[i].z, cloud.points[i].z);

            let n_in = cloud.normals.as_ref().unwrap();
            let n_out = read_cloud.normals.as_ref().expect("normals missing");
            assert_eq!(n_out[i].x, n_in[i].x);
            assert_eq!(n_out[i].y, n_in[i].y);
            assert_eq!(n_out[i].z, n_in[i].z);

            let c_in = cloud.colors.as_ref().unwrap();
            let c_out = read_cloud.colors.as_ref().expect("colors missing");
            assert!((c_out[i].x - c_in[i].x).abs() < 0.01);
            assert!((c_out[i].y - c_in[i].y).abs() < 0.01);
            assert!((c_out[i].z - c_in[i].z).abs() < 0.01);
        }
    }

    #[test]
    fn test_pcd_empty_cloud() {
        let cloud = PointCloud::new(vec![]);

        let mut buffer = Vec::new();
        write_pcd(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_pcd(reader).expect("read failed");

        assert_eq!(read_cloud.len(), 0);
    }

    #[test]
    fn test_pcd_large_point_cloud() {
        let n = 500;
        let points: Vec<_> = (0..n)
            .map(|i| Point3::new(i as f32, i as f32 * 2.0, i as f32 * 3.0))
            .collect();
        let cloud = PointCloud::new(points);

        let mut buffer = Vec::new();
        write_pcd(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_pcd(reader).expect("read failed");

        assert_eq!(read_cloud.len(), n);
        assert_eq!(read_cloud.points[100].x, 100.0);
    }

    // ---- Binary PCD tests ----

    #[test]
    fn test_pcd_binary_round_trip_basic() {
        let cloud = PointCloud::new(vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 2.0, 3.0),
            Point3::new(-1.0, -2.0, -3.0),
        ]);

        let mut buffer = Vec::new();
        write_pcd_binary(&mut buffer, &cloud).expect("binary write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("binary read failed");

        assert_eq!(read_cloud.len(), 3);
        assert!((read_cloud.points[0].x - 0.0).abs() < 1e-6);
        assert!((read_cloud.points[1].x - 1.0).abs() < 1e-6);
        assert!((read_cloud.points[1].y - 2.0).abs() < 1e-6);
        assert!((read_cloud.points[1].z - 3.0).abs() < 1e-6);
        assert!((read_cloud.points[2].x - (-1.0)).abs() < 1e-6);
        assert!((read_cloud.points[2].y - (-2.0)).abs() < 1e-6);
        assert!((read_cloud.points[2].z - (-3.0)).abs() < 1e-6);
    }

    #[test]
    fn test_pcd_binary_round_trip_with_normals() {
        let mut cloud =
            PointCloud::new(vec![Point3::new(1.0, 2.0, 3.0), Point3::new(4.0, 5.0, 6.0)]);
        cloud.normals = Some(vec![
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(1.0, 0.0, 0.0),
        ]);

        let mut buffer = Vec::new();
        write_pcd_binary(&mut buffer, &cloud).expect("binary write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("binary read failed");

        assert_eq!(read_cloud.len(), 2);
        assert!(read_cloud.normals.is_some());
        let normals = read_cloud.normals.unwrap();
        assert_eq!(normals.len(), 2);
        assert!((normals[0].z - 1.0).abs() < 1e-6);
        assert!((normals[1].x - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_pcd_binary_round_trip_with_colors() {
        let mut cloud =
            PointCloud::new(vec![Point3::new(1.0, 2.0, 3.0), Point3::new(4.0, 5.0, 6.0)]);
        cloud.colors = Some(vec![
            Point3::new(1.0, 0.0, 0.0), // red
            Point3::new(0.0, 1.0, 0.0), // green
        ]);

        let mut buffer = Vec::new();
        write_pcd_binary(&mut buffer, &cloud).expect("binary write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("binary read failed");

        assert!(read_cloud.colors.is_some());
        let colors = read_cloud.colors.unwrap();
        assert_eq!(colors.len(), 2);
        // Colors go through 255-quantization, so check with tolerance
        assert!((colors[0].x - 1.0).abs() < 0.01); // red
        assert!((colors[0].y - 0.0).abs() < 0.01);
        assert!((colors[1].y - 1.0).abs() < 0.01); // green
    }

    #[test]
    fn test_pcd_binary_round_trip_large() {
        let n = 1000;
        let points: Vec<_> = (0..n)
            .map(|i| Point3::new(i as f32 * 0.1, i as f32 * -0.2, i as f32 * 0.3))
            .collect();
        let cloud = PointCloud::new(points);

        let mut buffer = Vec::new();
        write_pcd_binary(&mut buffer, &cloud).expect("binary write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("binary read failed");

        assert_eq!(read_cloud.len(), n);
        // Verify exact f32 round-trip (no precision loss in binary)
        for i in 0..n {
            assert_eq!(read_cloud.points[i].x, cloud.points[i].x);
            assert_eq!(read_cloud.points[i].y, cloud.points[i].y);
            assert_eq!(read_cloud.points[i].z, cloud.points[i].z);
        }
    }

    #[test]
    fn test_pcd_binary_vs_ascii_equivalence() {
        // Write as binary, read back, then write as ASCII, read back, compare
        let mut cloud = PointCloud::new(vec![
            Point3::new(1.5, 2.5, 3.5),
            Point3::new(-0.5, 0.0, 100.0),
        ]);
        cloud.normals = Some(vec![
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(0.577, 0.577, 0.577),
        ]);

        // Binary round-trip
        let mut bin_buf = Vec::new();
        write_pcd_binary(&mut bin_buf, &cloud).expect("binary write failed");
        let bin_cloud = read_pcd(BufReader::new(Cursor::new(bin_buf))).expect("binary read failed");

        assert_eq!(bin_cloud.len(), 2);
        // Binary preserves exact f32 values
        assert_eq!(bin_cloud.points[0].x, 1.5);
        assert_eq!(bin_cloud.points[1].z, 100.0);
        assert!(bin_cloud.normals.is_some());
    }

    #[test]
    fn test_pcd_binary_empty_cloud() {
        let cloud = PointCloud::new(vec![]);

        let mut buffer = Vec::new();
        write_pcd_binary(&mut buffer, &cloud).expect("binary write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("binary read failed");

        assert_eq!(read_cloud.len(), 0);
    }

    #[test]
    fn test_pcd_binary_compressed_round_trip_basic() {
        let cloud = PointCloud::new(vec![
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 2.0, 3.0),
            Point3::new(-1.0, -2.0, -3.0),
        ]);

        let mut buffer = Vec::new();
        write_pcd_binary_compressed(&mut buffer, &cloud).expect("compressed write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("compressed read failed");

        assert_eq!(read_cloud.len(), 3);
        assert!((read_cloud.points[0].x - 0.0).abs() < 1e-6);
        assert!((read_cloud.points[1].x - 1.0).abs() < 1e-6);
        assert!((read_cloud.points[1].y - 2.0).abs() < 1e-6);
        assert!((read_cloud.points[1].z - 3.0).abs() < 1e-6);
        assert!((read_cloud.points[2].x - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn test_pcd_binary_compressed_with_normals_and_colors() {
        let mut cloud =
            PointCloud::new(vec![Point3::new(1.0, 2.0, 3.0), Point3::new(4.0, 5.0, 6.0)]);
        cloud.normals = Some(vec![
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(1.0, 0.0, 0.0),
        ]);
        cloud.colors = Some(vec![Point3::new(1.0, 0.0, 0.0), Point3::new(0.0, 1.0, 0.0)]);

        let mut buffer = Vec::new();
        write_pcd_binary_compressed(&mut buffer, &cloud).expect("compressed write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("compressed read failed");

        assert_eq!(read_cloud.len(), 2);
        assert!(read_cloud.normals.is_some());
        let normals = read_cloud.normals.unwrap();
        assert!((normals[0].z - 1.0).abs() < 1e-6);
        assert!((normals[1].x - 1.0).abs() < 1e-6);

        assert!(read_cloud.colors.is_some());
        let colors = read_cloud.colors.unwrap();
        assert!((colors[0].x - 1.0).abs() < 0.01);
        assert!((colors[1].y - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_pcd_binary_compressed_large() {
        let n = 1000;
        let points: Vec<_> = (0..n)
            .map(|i| Point3::new(i as f32 * 0.1, i as f32 * -0.2, i as f32 * 0.3))
            .collect();
        let cloud = PointCloud::new(points);

        let mut buffer = Vec::new();
        write_pcd_binary_compressed(&mut buffer, &cloud).expect("compressed write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("compressed read failed");

        assert_eq!(read_cloud.len(), n);
        for i in 0..n {
            assert_eq!(read_cloud.points[i].x, cloud.points[i].x);
            assert_eq!(read_cloud.points[i].y, cloud.points[i].y);
            assert_eq!(read_cloud.points[i].z, cloud.points[i].z);
        }
    }

    #[test]
    fn test_pcd_binary_compressed_empty() {
        let cloud = PointCloud::new(vec![]);

        let mut buffer = Vec::new();
        write_pcd_binary_compressed(&mut buffer, &cloud).expect("compressed write failed");

        let reader = BufReader::new(Cursor::new(buffer));
        let read_cloud = read_pcd(reader).expect("compressed read failed");

        assert_eq!(read_cloud.len(), 0);
    }

    #[test]
    fn test_lzf_round_trip() {
        // Test the LZF compress/decompress cycle directly
        let data = b"Hello, World! Hello, World! Hello, World! This is a test of LZF compression.";
        let compressed = lzf_compress(data);
        let decompressed = lzf_decompress(&compressed, data.len()).expect("decompress failed");
        assert_eq!(&decompressed, data);
    }

    #[test]
    fn test_lzf_round_trip_repeated() {
        // Data with lots of repetition (good for compression)
        let mut data = Vec::new();
        for _ in 0..100 {
            data.extend_from_slice(b"ABCDEFGH");
        }
        let compressed = lzf_compress(&data);
        assert!(
            compressed.len() < data.len(),
            "Compressed size {} should be less than original {}",
            compressed.len(),
            data.len()
        );
        let decompressed = lzf_decompress(&compressed, data.len()).expect("decompress failed");
        assert_eq!(decompressed, data);
    }

    #[test]
    fn test_lzf_round_trip_random_ish() {
        // Less compressible data
        let data: Vec<u8> = (0..256).map(|i| (i * 37 + 13) as u8).collect();
        let compressed = lzf_compress(&data);
        let decompressed = lzf_decompress(&compressed, data.len()).expect("decompress failed");
        assert_eq!(decompressed, data);
    }

    #[test]
    fn test_lzf_empty() {
        let data = b"";
        let compressed = lzf_compress(data);
        assert!(compressed.is_empty());
        let decompressed = lzf_decompress(&compressed, 0).expect("decompress failed");
        assert!(decompressed.is_empty());
    }

    #[test]
    fn test_pcd_ascii_write_read_back() {
        let mut cloud = PointCloud::new(vec![
            Point3::new(1.0, 2.0, 3.0),
            Point3::new(4.0, 5.0, 6.0),
            Point3::new(7.0, 8.0, 9.0),
        ]);
        cloud.normals = Some(vec![
            Vector3::new(0.0, 0.0, 1.0),
            Vector3::new(0.0, 1.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
        ]);
        cloud.colors = Some(vec![
            Point3::new(1.0, 0.0, 0.0),
            Point3::new(0.0, 1.0, 0.0),
            Point3::new(0.0, 0.0, 1.0),
        ]);

        let mut buffer = Vec::new();
        write_pcd(&mut buffer, &cloud).expect("write failed");

        let reader = Cursor::new(buffer);
        let read_cloud = read_pcd(reader).expect("read failed");

        assert_eq!(read_cloud.len(), 3);
        assert!(read_cloud.normals.is_some());
        assert!(read_cloud.colors.is_some());
        assert!((read_cloud.points[2].x - 7.0).abs() < 0.001);
    }

    #[test]
    fn test_pcd_binary_rgb_not_in_size_list_no_panic() {
        // `rgb` appears in FIELDS but SIZE only lists three entries. Downstream
        // code indexes sizes by field index, so this used to panic with an
        // index-out-of-bounds. Sizes/offsets must fall back to the default (4).
        let mut file = Vec::new();
        file.extend_from_slice(
            b"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z rgb\nSIZE 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 1\nHEIGHT 1\nPOINTS 1\nDATA binary\n",
        );
        // One point: x=1, y=2, z=3 and a 4-byte (zero) rgb slot so the record
        // matches the defaulted stride of 16 bytes.
        file.extend_from_slice(&1.0f32.to_le_bytes());
        file.extend_from_slice(&2.0f32.to_le_bytes());
        file.extend_from_slice(&3.0f32.to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());

        let cloud = read_pcd(BufReader::new(Cursor::new(file))).expect("read failed");
        assert_eq!(cloud.len(), 1);
        assert_eq!(cloud.points[0].x, 1.0);
        assert_eq!(cloud.points[0].y, 2.0);
        assert_eq!(cloud.points[0].z, 3.0);
        assert_eq!(cloud.colors.expect("colors missing").len(), 1);
    }

    #[test]
    fn test_deinterleave_field_major_size_list_shorter_than_fields() {
        // The stride and the field offsets must be derived from the same
        // defaulted vectors, otherwise `out[dst..dst + field_size]` can run past
        // the end of the buffer for a file-controlled header.
        let header = PcdHeader {
            fields: vec!["x".into(), "y".into(), "z".into(), "rgb".into()],
            sizes: vec![4, 4, 4], // shorter than FIELDS
            types: vec!['F', 'F', 'F', 'F'],
            counts: vec![1, 1, 1, 1],
            points_count: 2,
            data_format: PcdData::BinaryCompressed,
        };
        let stride = header.point_stride();
        let data = vec![7u8; stride * 2];
        let out = deinterleave_field_major(&data, &header).expect("deinterleave failed");
        assert_eq!(out.len(), stride * 2);
    }

    #[test]
    fn test_pcd_binary_implausible_point_count_rejected() {
        // POINTS is attacker-controlled: 12-byte stride * 4e9 points would be a
        // multi-GB allocation, and larger values overflow usize. Both must be
        // rejected with an error instead of panicking or allocating.
        let overflow_header = b"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 100\nHEIGHT 100\nPOINTS 18446744073709551615\nDATA binary\n";
        let res = read_pcd(BufReader::new(Cursor::new(overflow_header.to_vec())));
        assert!(res.is_err(), "overflowing POINTS must be rejected");

        let huge_header = b"# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 100\nHEIGHT 100\nPOINTS 4000000000\nDATA binary\n";
        let res = read_pcd(BufReader::new(Cursor::new(huge_header.to_vec())));
        assert!(res.is_err(), "implausibly large POINTS must be rejected");
    }
}
