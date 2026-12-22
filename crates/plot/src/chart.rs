//! Chart and Plot types

use crate::PlotError;
use crate::colormap::Heatmap;
use crate::style::Style;

/// Type of plot to create
///
/// The types that need more than one `x` and one `y` per point carry the rest
/// themselves. The [`Figure`] methods build them.
#[derive(Debug, Clone, Default)]
pub enum PlotType {
    #[default]
    Line,
    Scatter,
    Bar,
    /// A histogram without its bin edges. Nothing can draw it, so saving is an
    /// error; use [`Figure::hist`] or [`PlotType::Bins`].
    Histogram,
    /// A heatmap without its matrix. Nothing can draw it, so saving is an
    /// error; use [`Figure::imshow`] or [`PlotType::Image`].
    Heatmap,
    /// Bars that fill the space between consecutive bin edges. There is one
    /// edge more than there are points, in ascending order; `y` holds the
    /// heights.
    Bins(Vec<f64>),
    /// A line with an error bar at every point.
    ErrorBar(ErrorBars),
    /// The area between `y` and this second curve over the same `x`.
    FillBetween(Vec<f64>),
    /// A matrix drawn as coloured cells. `x` and `y` are not used.
    Image(Box<Heatmap>),
}

/// How far the error bars of a series reach below and above each point.
///
/// Every list holds one distance per point, not negative. An empty list means
/// no bar in that direction.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ErrorBars {
    pub x_below: Vec<f64>,
    pub x_above: Vec<f64>,
    pub y_below: Vec<f64>,
    pub y_above: Vec<f64>,
}

impl ErrorBars {
    /// Vertical bars of the same length on both sides.
    pub fn symmetric(y_error: &[f64]) -> Self {
        Self {
            y_below: y_error.to_vec(),
            y_above: y_error.to_vec(),
            ..Default::default()
        }
    }

    /// Distances of point `i` as `[left, right, below, above]`, with 0 where
    /// there is no usable one.
    pub(crate) fn at(&self, i: usize) -> [f64; 4] {
        [&self.x_below, &self.x_above, &self.y_below, &self.y_above].map(|v| {
            v.get(i)
                .copied()
                .filter(|e| e.is_finite() && *e >= 0.0)
                .unwrap_or(0.0)
        })
    }
}

/// Count `data` into `bins` equal bins, like `numpy.histogram`.
///
/// Returns the `bins + 1` edges and the counts. The bins span the finite values;
/// each holds its lower edge, and the last one its upper edge too. When all
/// values are equal the range is half a unit to each side. `NaN` values are
/// ignored, as in Matplotlib's `hist`.
///
/// # Errors
///
/// [`PlotError::InvalidData`] without bins, without values, or with an infinite
/// value.
///
/// ```
/// let (edges, counts) = cv_plot::histogram(&[0.0, 0.5, 1.0, 1.5, 2.0], 2)?;
/// assert_eq!(edges, [0.0, 1.0, 2.0]);
/// assert_eq!(counts, [2.0, 3.0]);
/// # Ok::<(), cv_plot::PlotError>(())
/// ```
pub fn histogram(data: &[f64], bins: usize) -> Result<(Vec<f64>, Vec<f64>), PlotError> {
    let error = |message: &str| Err(PlotError::InvalidData(format!("histogram: {message}")));
    if bins == 0 || bins > MAX_BINS {
        return error(&format!("{bins} bins; it needs between 1 and {MAX_BINS}"));
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in data.iter().filter(|v| !v.is_nan()) {
        (lo, hi) = (lo.min(v), hi.max(v));
    }
    if lo > hi {
        return error("no values");
    }
    if !(hi - lo).is_finite() {
        return error("the values span an infinite range");
    }
    if lo == hi {
        (lo, hi) = (lo - 0.5, hi + 0.5);
    }
    let step = (hi - lo) / bins as f64;
    let mut edges: Vec<f64> = (0..=bins).map(|i| i as f64 * step + lo).collect();
    edges[bins] = hi;

    let mut counts = vec![0.0; bins];
    for &v in data.iter().filter(|v| !v.is_nan()) {
        let mut bin = (((v - lo) / (hi - lo) * bins as f64) as usize).min(bins - 1);
        // The division can land next to the bin that the rounded edges say.
        if v < edges[bin] {
            bin -= 1;
        } else if bin + 1 < bins && v >= edges[bin + 1] {
            bin += 1;
        }
        counts[bin] += 1.0;
    }
    Ok((edges, counts))
}

/// Largest number of histogram bins; far more than there are pixels.
const MAX_BINS: usize = 1 << 20;

/// A data series for plotting
///
/// `x` and `y` are the pair of coordinate vectors. Every renderer walks them
/// with `zip`, so they must be the same length: `to_svg` draws the shorter of
/// the two, and `save_svg`/`save_html` reject a series whose lengths differ
/// rather than write a file that quietly holds less data than the series does.
/// Extra data in [`Series::plot_type`] is held to the same rule.
#[derive(Debug, Clone)]
pub struct Series {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub label: String,
    pub plot_type: PlotType,
    pub style: Style,
}

impl Series {
    /// Create a new series from x and y data
    pub fn new(x: Vec<f64>, y: Vec<f64>, label: &str) -> Self {
        Self {
            x,
            y,
            label: label.to_string(),
            plot_type: PlotType::default(),
            style: Style::default(),
        }
    }

    /// Create a scatter plot series
    pub fn scatter(x: Vec<f64>, y: Vec<f64>, label: &str) -> Self {
        Self {
            x,
            y,
            label: label.to_string(),
            plot_type: PlotType::Scatter,
            style: Style::default(),
        }
    }

    /// Create a bar chart series
    pub fn bar(x: Vec<f64>, y: Vec<f64>, label: &str) -> Self {
        Self {
            x,
            y,
            label: label.to_string(),
            plot_type: PlotType::Bar,
            style: Style::default(),
        }
    }

    /// Create a line with error bars, which may differ per side and direction
    pub fn errorbar(x: Vec<f64>, y: Vec<f64>, errors: ErrorBars, label: &str) -> Self {
        Self {
            plot_type: PlotType::ErrorBar(errors),
            ..Self::new(x, y, label)
        }
    }

    /// Set the style
    pub fn style(mut self, style: Style) -> Self {
        self.style = style;
        self
    }
}

/// A subplot within a figure
#[derive(Debug, Clone)]
pub struct SubPlot {
    pub series: Vec<Series>,
    pub title: String,
    pub x_label: String,
    pub y_label: String,
}

impl Default for SubPlot {
    fn default() -> Self {
        Self {
            series: Vec::new(),
            title: String::new(),
            x_label: "X".to_string(),
            y_label: "Y".to_string(),
        }
    }
}

/// Largest grid `subplot()` will allocate.
///
/// The panel count comes from two caller-supplied `usize`s, so `subplot()`
/// would otherwise try to allocate `rows * cols` panels for any pair of large
/// arguments - an out-of-memory abort for `subplot(usize::MAX, 2, 0)`. A cap
/// keeps a degenerate call from taking the process down; the grid shape itself
/// is still recorded verbatim.
const MAX_SUBPLOTS: usize = 4096;

/// Main plot/figure container
#[derive(Debug, Clone)]
pub struct Figure {
    pub title: String,
    pub width: f64,
    pub height: f64,
    pub subplots: Vec<SubPlot>,
    pub legend: bool,
    pub grid: bool,
    /// Grid shape requested by [`Figure::subplot`], as `(rows, cols)`.
    ///
    /// `None` until `subplot()` is called, in which case the exporter lays the
    /// panels out in a single row. A grid that is too small for
    /// `subplots.len()` (only possible if the panels were pushed by hand) falls
    /// back to the same single row.
    pub subplot_grid: Option<(usize, usize)>,
    /// Panel that the `&mut self` builder methods write into, i.e. the `index`
    /// last passed to [`Figure::subplot`].
    ///
    /// Clamped against `subplots.len()` on every use, so it can never address a
    /// panel that does not exist - including after a caller mutates the public
    /// `subplots` vector directly.
    pub current: usize,
}

impl Figure {
    /// Create a new figure
    pub fn new(title: &str) -> Self {
        Self {
            title: title.to_string(),
            width: 800.0,
            height: 600.0,
            subplots: vec![SubPlot::default()],
            legend: true,
            grid: true,
            subplot_grid: None,
            current: 0,
        }
    }

    /// Index of the subplot the builder methods below write into.
    ///
    /// `subplots` and `current` are public and can drift apart, so the value is
    /// clamped at the point of use rather than when it is written.
    fn active_panel(&self) -> Option<usize> {
        if self.subplots.is_empty() {
            None
        } else {
            Some(self.current.min(self.subplots.len() - 1))
        }
    }

    /// Set figure size
    pub fn size(mut self, width: f64, height: f64) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// Enable/disable legend
    pub fn legend(mut self, show: bool) -> Self {
        self.legend = show;
        self
    }

    /// Enable/disable grid
    pub fn grid(mut self, show: bool) -> Self {
        self.grid = show;
        self
    }

    /// Add a series to the current subplot
    pub fn add_series(&mut self, x: &[f64], y: &[f64], label: &str) -> &mut Self {
        if let Some(panel) = self.active_panel() {
            self.subplots[panel]
                .series
                .push(Series::new(x.to_vec(), y.to_vec(), label));
        }
        self
    }

    /// Add a scatter series
    pub fn scatter(&mut self, x: &[f64], y: &[f64], label: &str) -> &mut Self {
        if let Some(panel) = self.active_panel() {
            self.subplots[panel]
                .series
                .push(Series::scatter(x.to_vec(), y.to_vec(), label));
        }
        self
    }

    /// Add a bar series
    pub fn bar(&mut self, x: &[f64], y: &[f64], label: &str) -> &mut Self {
        if let Some(panel) = self.active_panel() {
            self.subplots[panel]
                .series
                .push(Series::bar(x.to_vec(), y.to_vec(), label));
        }
        self
    }

    /// Add a series that was built or styled by hand
    ///
    /// ```
    /// use cv_plot::{Figure, Series, Style};
    ///
    /// let mut fig = Figure::new("styled");
    /// let dashed = Series::new(vec![0.0, 1.0], vec![1.0, 0.0], "fit");
    /// fig.add(dashed.style(Style::new("#d62728").line_width(1.0)));
    /// ```
    pub fn add(&mut self, series: Series) -> &mut Self {
        if let Some(panel) = self.active_panel() {
            self.subplots[panel].series.push(series);
        }
        self
    }

    /// Add a histogram of `data` with equal bins, like Matplotlib's `hist`.
    ///
    /// See [`histogram`] for how values are counted and what is an error.
    ///
    /// ```
    /// let mut fig = cv_plot::Figure::new("residuals");
    /// fig.hist(&[0.1, 0.4, 0.35, 0.8], 10, "pixels")?;
    /// # Ok::<(), cv_plot::PlotError>(())
    /// ```
    pub fn hist(&mut self, data: &[f64], bins: usize, label: &str) -> Result<&mut Self, PlotError> {
        let (edges, counts) = histogram(data, bins)?;
        let centers = edges.windows(2).map(|e| (e[0] + e[1]) / 2.0).collect();
        Ok(self.add(Series {
            plot_type: PlotType::Bins(edges),
            ..Series::new(centers, counts, label)
        }))
    }

    /// Add a matrix as coloured cells with a colorbar, like Matplotlib's
    /// `imshow`. See [`Heatmap`] for the options and an example.
    ///
    /// The panel then uses pixel coordinates with `y` growing downwards.
    pub fn imshow(&mut self, heatmap: Heatmap) -> &mut Self {
        self.add(Series {
            plot_type: PlotType::Image(Box::new(heatmap)),
            ..Series::new(Vec::new(), Vec::new(), "")
        })
    }

    /// Add a line with symmetric vertical error bars, like Matplotlib's
    /// `errorbar`. [`Series::errorbar`] takes other kinds.
    ///
    /// ```
    /// let mut fig = cv_plot::Figure::new("drift");
    /// fig.errorbar(&[0.0, 1.0, 2.0], &[0.1, 0.3, 0.2], &[0.05, 0.1, 0.02], "ATE");
    /// assert!(cv_plot::to_png(&fig, 1.0).is_ok());
    /// ```
    pub fn errorbar(&mut self, x: &[f64], y: &[f64], y_error: &[f64], label: &str) -> &mut Self {
        let errors = ErrorBars::symmetric(y_error);
        self.add(Series::errorbar(x.to_vec(), y.to_vec(), errors, label))
    }

    /// Fill the area between two curves over the same `x`, like Matplotlib's
    /// `fill_between`. The curves may cross.
    ///
    /// ```
    /// use cv_plot::{Figure, Style};
    ///
    /// let mut fig = Figure::new("band");
    /// fig.fill_between(&[0.0, 1.0], &[0.0, 1.0], &[1.0, 3.0], "95%");
    /// fig.subplots[0].series[0].style = Style::new("#1f77b4").alpha(0.3);
    /// ```
    pub fn fill_between(&mut self, x: &[f64], y1: &[f64], y2: &[f64], label: &str) -> &mut Self {
        self.add(Series {
            plot_type: PlotType::FillBetween(y2.to_vec()),
            ..Series::new(x.to_vec(), y1.to_vec(), label)
        })
    }

    /// Set the title of the current subplot.
    ///
    /// This is the *panel* title, not the figure title (which is set through
    /// `Figure::new` or `Plot::title`). A figure with one panel draws the
    /// figure title, falling back to this one when the figure has no title of
    /// its own; a figure with several panels draws this one above the panel it
    /// belongs to.
    pub fn title(&mut self, title: &str) -> &mut Self {
        if let Some(panel) = self.active_panel() {
            self.subplots[panel].title = title.to_string();
        }
        self
    }

    /// Set axis labels on the current subplot
    pub fn labels(&mut self, x_label: &str, y_label: &str) -> &mut Self {
        if let Some(panel) = self.active_panel() {
            self.subplots[panel].x_label = x_label.to_string();
            self.subplots[panel].y_label = y_label.to_string();
        }
        self
    }

    /// Add a new subplot, or select an existing one, and make it current.
    ///
    /// `rows` x `cols` is the grid the figure is laid out in and `index` is the
    /// panel inside it, counted from 0 in row-major order - the same order the
    /// panels are drawn in. Everything added afterwards (`add_series`,
    /// `scatter`, `bar`, `title`, `labels`) goes into that panel until the next
    /// `subplot()` call.
    ///
    /// The panel list grows to `rows * cols` entries if it is smaller, so
    /// `subplot(2, 2, 3)` is a legal way to reach the last panel of a fresh 2x2
    /// grid. `rows` or `cols` of 0 is treated as 1, an `index` past the last
    /// panel selects the last panel, and the whole call is capped at
    /// [`MAX_SUBPLOTS`] panels so that a degenerate argument cannot ask for an
    /// unbounded allocation.
    ///
    /// # Example
    ///
    /// ```
    /// use cv_plot::Figure;
    ///
    /// let mut fig = Figure::new("two panels");
    /// fig.subplot(2, 1, 0).add_series(&[0.0, 1.0], &[0.0, 1.0], "top");
    /// fig.subplot(2, 1, 1).add_series(&[0.0, 1.0], &[1.0, 0.0], "bottom");
    ///
    /// assert!(fig.subplots[0].series[0].label == "top");
    /// assert!(fig.subplots[1].series[0].label == "bottom");
    /// ```
    pub fn subplot(&mut self, rows: usize, cols: usize, index: usize) -> &mut Self {
        let rows = rows.max(1);
        let cols = cols.max(1);
        // Saturating, because the product is caller-supplied and would overflow
        // in debug builds for large arguments (and wrap to a small number in
        // release, silently allocating the wrong grid).
        let panels = rows.saturating_mul(cols).min(MAX_SUBPLOTS);
        while self.subplots.len() < panels {
            self.subplots.push(SubPlot::default());
        }
        self.subplot_grid = Some((rows, cols));
        self.current = index.min(self.subplots.len() - 1);
        self
    }
}

/// Simple plot builder (single plot)
pub struct Plot {
    figure: Figure,
}

impl Plot {
    /// Create a new plot
    pub fn new(title: &str) -> Self {
        Self {
            figure: Figure::new(title),
        }
    }

    /// Add a data series
    pub fn add_series(&mut self, x: &[f64], y: &[f64], label: &str) -> &mut Self {
        self.figure.add_series(x, y, label);
        self
    }

    /// Add a scatter series
    pub fn scatter(&mut self, x: &[f64], y: &[f64], label: &str) -> &mut Self {
        self.figure.scatter(x, y, label);
        self
    }

    /// Add a histogram; see [`Figure::hist`]
    pub fn hist(&mut self, data: &[f64], bins: usize, label: &str) -> Result<&mut Self, PlotError> {
        self.figure.hist(data, bins, label)?;
        Ok(self)
    }

    /// Add a matrix as coloured cells; see [`Figure::imshow`]
    pub fn imshow(&mut self, heatmap: Heatmap) -> &mut Self {
        self.figure.imshow(heatmap);
        self
    }

    /// Add a line with error bars; see [`Figure::errorbar`]
    pub fn errorbar(&mut self, x: &[f64], y: &[f64], y_error: &[f64], label: &str) -> &mut Self {
        self.figure.errorbar(x, y, y_error, label);
        self
    }

    /// Fill the area between two curves; see [`Figure::fill_between`]
    pub fn fill_between(&mut self, x: &[f64], y1: &[f64], y2: &[f64], label: &str) -> &mut Self {
        self.figure.fill_between(x, y1, y2, label);
        self
    }

    /// Set the figure title
    ///
    /// Note the deliberate difference from [`Figure::title`], which sets the
    /// title of the *current subplot*: a `Plot` owns one figure and has no
    /// panels to name.
    pub fn title(&mut self, title: &str) -> &mut Self {
        self.figure.title = title.to_string();
        self
    }

    /// Set axis labels
    pub fn labels(&mut self, x_label: &str, y_label: &str) -> &mut Self {
        self.figure.labels(x_label, y_label);
        self
    }

    /// Enable legend
    pub fn legend(&mut self, show: bool) -> &mut Self {
        self.figure.legend = show;
        self
    }

    /// Enable grid
    pub fn grid(&mut self, show: bool) -> &mut Self {
        self.figure.grid = show;
        self
    }

    /// Set size
    pub fn size(&mut self, width: f64, height: f64) -> &mut Self {
        self.figure.width = width;
        self.figure.height = height;
        self
    }

    /// Get the figure
    pub fn build(self) -> Figure {
        self.figure
    }

    /// Save to a file in the format its extension names: `.png`, `.html` or
    /// `.htm`, and SVG for everything else
    pub fn save(&self, path: &str) -> Result<(), PlotError> {
        let extension = std::path::Path::new(path)
            .extension()
            .and_then(|e| e.to_str());
        match extension.map(str::to_ascii_lowercase).as_deref() {
            Some("png") => crate::export::save_png(&self.figure, path),
            Some("html" | "htm") => crate::export::save_html(&self.figure, path),
            _ => crate::export::save_svg(&self.figure, path),
        }
    }

    /// Save to PNG file; see [`save_png`](crate::save_png)
    pub fn save_png(&self, path: &str) -> Result<(), PlotError> {
        crate::export::save_png(&self.figure, path)
    }

    /// Save to HTML file
    pub fn save_html(&self, path: &str) -> Result<(), PlotError> {
        crate::export::save_html(&self.figure, path)
    }

    /// Convert to SVG string
    pub fn to_svg(&self) -> String {
        crate::export::to_svg(&self.figure)
    }

    /// Convert to HTML string
    pub fn to_html(&self) -> String {
        crate::export::to_html(&self.figure)
    }
}
