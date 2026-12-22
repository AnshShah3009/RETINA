//! Colour maps and heatmap data.

use crate::PlotError;

/// 256 RGB entries per map, in the order of [`Colormap`]. `colormap/generate.py`
/// writes the file.
static MAPS: &[u8; 6 * 768] = include_bytes!("colormap/maps.bin");

/// How a value becomes a colour. These are the Matplotlib maps of the same name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Colormap {
    /// Perceptually uniform, dark blue to yellow. Matplotlib's default.
    #[default]
    Viridis,
    /// Perceptually uniform, blue to yellow through magenta.
    Plasma,
    /// Perceptually uniform, black to pale yellow through red.
    Inferno,
    /// Perceptually uniform, black to pale yellow through purple.
    Magma,
    /// Black to white.
    Gray,
    /// Blue, cyan, yellow, red. Its bands suggest edges that are not in the
    /// data; use it to compare with older figures.
    Jet,
}

impl Colormap {
    /// The colour at `t`, where 0 is the low end and 1 the high end. Values
    /// outside are clamped, and `NaN` has no colour.
    ///
    /// ```
    /// use cv_plot::Colormap;
    ///
    /// assert_eq!(Colormap::Viridis.rgb(0.0), Some([68, 1, 84]));
    /// assert_eq!(Colormap::Viridis.rgb(f64::NAN), None);
    /// ```
    pub fn rgb(self, t: f64) -> Option<[u8; 3]> {
        if t.is_nan() {
            return None;
        }
        // The cast saturates, so everything below 0 is entry 0.
        let index = ((t * 256.0) as usize).min(255);
        let at = self as usize * 768 + index * 3;
        Some([MAPS[at], MAPS[at + 1], MAPS[at + 2]])
    }
}

/// A matrix drawn as coloured cells, like Matplotlib's `imshow`.
///
/// Row 0 is at the top. Cell `(row, col)` is centred on `x = col`, `y = row`, so
/// points and lines added to the same panel use pixel coordinates.
///
/// ```
/// use cv_plot::{Colormap, Figure, Heatmap, to_png};
///
/// let depth: Vec<f64> = (0..12).map(f64::from).collect();
/// let heatmap = Heatmap::new(&depth, 3, 4)?.colormap(Colormap::Magma);
/// let mut fig = Figure::new("depth");
/// fig.imshow(heatmap).scatter(&[1.0], &[2.0], "keypoint");
/// assert!(to_png(&fig, 1.0)?.starts_with(b"\x89PNG"));
/// # Ok::<(), cv_plot::PlotError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Heatmap {
    values: Vec<f64>,
    rows: usize,
    cols: usize,
    colormap: Colormap,
    range: Option<(f64, f64)>,
    pub(crate) colorbar: bool,
    pub(crate) equal_aspect: bool,
}

impl Heatmap {
    /// `values` holds the matrix row by row. `NaN` and infinite cells are left
    /// blank. The colours span the finite values unless [`Heatmap::range`] says
    /// otherwise, a colorbar is drawn, and cells are square.
    pub fn new(values: &[f64], rows: usize, cols: usize) -> Result<Self, PlotError> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(values.len()) {
            return Err(PlotError::InvalidData(format!(
                "a {rows}x{cols} heatmap needs that many values and at least one, got {}",
                values.len()
            )));
        }
        Ok(Self {
            values: values.to_vec(),
            rows,
            cols,
            colormap: Colormap::default(),
            range: None,
            colorbar: true,
            equal_aspect: true,
        })
    }

    /// Choose the colour map.
    pub fn colormap(mut self, colormap: Colormap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Set the values that get the first and the last colour, Matplotlib's
    /// `vmin` and `vmax`. Values outside get the end colours.
    pub fn range(mut self, low: f64, high: f64) -> Self {
        self.range = Some((low, high));
        self
    }

    /// Show or hide the colorbar.
    pub fn colorbar(mut self, show: bool) -> Self {
        self.colorbar = show;
        self
    }

    /// Keep cells square (`true`), or stretch the matrix over the panel.
    pub fn equal_aspect(mut self, equal: bool) -> Self {
        self.equal_aspect = equal;
        self
    }

    /// Rows and columns.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// The values of the first and the last colour, or `None` if there is no
    /// finite value to choose them from.
    pub fn limits(&self) -> Option<(f64, f64)> {
        self.range.or_else(|| {
            let finite = self.values.iter().filter(|v| v.is_finite());
            finite.fold(None, |range, &v| match range {
                None => Some((v, v)),
                Some((lo, hi)) => Some((f64::min(lo, v), f64::max(hi, v))),
            })
        })
    }

    /// Why this heatmap cannot be drawn, if it cannot.
    pub(crate) fn problem(&self) -> Option<String> {
        match self.limits() {
            None => Some("has no finite value".to_string()),
            Some((lo, hi)) if !(lo.is_finite() && hi.is_finite() && lo <= hi) => {
                Some(format!("has the colour range {lo}..{hi}"))
            }
            Some(_) => None,
        }
    }

    /// One RGBA pixel per cell.
    pub(crate) fn pixels(&self) -> Pixels {
        let (lo, hi) = self.limits().unwrap_or((0.0, 1.0));
        // A constant matrix is all low end, as in Matplotlib.
        let scale = if hi > lo { 1.0 / (hi - lo) } else { 0.0 };
        let mut rgba = Vec::with_capacity(self.values.len() * 4);
        for &v in &self.values {
            let color = if v.is_finite() {
                self.colormap.rgb((v - lo) * scale)
            } else {
                None
            };
            match color {
                Some([r, g, b]) => rgba.extend([r, g, b, 255]),
                None => rgba.extend([0; 4]),
            }
        }
        Pixels {
            width: self.cols,
            height: self.rows,
            rgba,
        }
    }

    /// The colour scale, high end at the top.
    pub(crate) fn colorbar_pixels(&self) -> Pixels {
        let rgba = (0..256)
            .rev()
            .filter_map(|i| self.colormap.rgb(i as f64 / 255.0))
            .flat_map(|[r, g, b]| [r, g, b, 255])
            .collect();
        Pixels {
            width: 1,
            height: 256,
            rgba,
        }
    }
}

/// An RGBA image, row by row.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Pixels {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Matplotlib 3.11: `colormaps[name](Normalize(0, 1)(v), bytes=True)`.
    #[test]
    fn colours_match_matplotlib() {
        let v = [-1.0, 0.0, 0.1, 0.25, 0.5, 1.0 / 3.0, 0.75, 0.999, 1.0, 2.0];
        let viridis = [
            [68, 1, 84],
            [68, 1, 84],
            [72, 35, 116],
            [58, 82, 139],
            [32, 144, 140],
            [48, 103, 141],
            [94, 201, 97],
            [253, 231, 36],
            [253, 231, 36],
            [253, 231, 36],
        ];
        let jet = [
            [0, 0, 127],
            [0, 0, 127],
            [0, 0, 241],
            [0, 128, 255],
            [124, 255, 121],
            [0, 212, 255],
            [255, 148, 0],
            [127, 0, 0],
            [127, 0, 0],
            [127, 0, 0],
        ];
        let gray = [0, 0, 25, 64, 128, 85, 192, 255, 255, 255];
        for (i, &t) in v.iter().enumerate() {
            assert_eq!(Colormap::Viridis.rgb(t), Some(viridis[i]), "viridis {t}");
            assert_eq!(Colormap::Jet.rgb(t), Some(jet[i]), "jet {t}");
            assert_eq!(Colormap::Gray.rgb(t), Some([gray[i]; 3]), "gray {t}");
        }
    }

    #[test]
    fn pixels_normalise_the_finite_values() {
        let map = Heatmap::new(&[1.0, f64::NAN, 3.0, f64::INFINITY], 2, 2).unwrap();
        assert_eq!(map.limits(), Some((1.0, 3.0)));
        let rgba = map.pixels().rgba;
        assert_eq!(rgba[..8], [68, 1, 84, 255, 0, 0, 0, 0]);
        assert_eq!(rgba[8..], [253, 231, 36, 255, 0, 0, 0, 0]);
        let flat = Heatmap::new(&[3.0; 4], 2, 2).unwrap().pixels();
        assert_eq!(flat.rgba[..4], [68, 1, 84, 255]);
        assert_eq!(map.colorbar_pixels().rgba[..3], [253, 231, 36]);
    }
}
