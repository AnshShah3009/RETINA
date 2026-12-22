//! PNG export: the pixels must show what the SVG describes.

use cv_plot::{Figure, PlotError, Series, Style, save_png, to_png};

struct Image {
    width: usize,
    height: usize,
    rgb: Vec<u8>,
}

impl Image {
    fn of(figure: &Figure, scale: f64) -> Self {
        let bytes = to_png(figure, scale).unwrap();
        let mut reader = png::Decoder::new(std::io::Cursor::new(bytes))
            .read_info()
            .unwrap();
        let mut rgb = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut rgb).unwrap();
        assert_eq!(
            (info.color_type, info.bit_depth),
            (png::ColorType::Rgb, png::BitDepth::Eight)
        );
        Self {
            width: info.width as usize,
            height: info.height as usize,
            rgb,
        }
    }

    fn at(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.width + x) * 3;
        [self.rgb[i], self.rgb[i + 1], self.rgb[i + 2]]
    }

    /// Bounding box `(x0, y0, x1, y1)` and number of the pixels like this.
    fn find(
        &self,
        like: impl Fn([u8; 3]) -> bool,
    ) -> Option<((usize, usize, usize, usize), usize)> {
        let mut found: Option<((usize, usize, usize, usize), usize)> = None;
        for y in 0..self.height {
            for x in (0..self.width).filter(|&x| like(self.at(x, y))) {
                let (b, n) = found.unwrap_or(((x, y, x, y), 0));
                found = Some(((b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y)), n + 1));
            }
        }
        found
    }

    /// Pixels that are not white in a region.
    fn ink(&self, xs: std::ops::Range<usize>, ys: std::ops::Range<usize>) -> usize {
        ys.flat_map(|y| xs.clone().map(move |x| (x, y)))
            .filter(|&(x, y)| self.at(x, y) != [255; 3])
            .count()
    }
}

fn plain(series: Series) -> Figure {
    let mut figure = Figure::new("").size(400.0, 300.0).grid(false).legend(false);
    figure.add(series);
    figure
}

/// A 400x300 figure keeps 60 pixels free on the left and 40 at the bottom. The
/// test reads the plot area from the axes instead of repeating the constants.
fn plot_area(image: &Image) -> (usize, usize, usize, usize) {
    image.find(|c| c == [0; 3]).expect("no axes").0
}

#[test]
fn a_square_marker_lands_on_its_point() {
    let square = Style {
        marker: "s".into(),
        marker_size: 20.0,
        ..Style::new("#ff0000")
    };
    let mut series = Series::scatter(vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], "s");
    series.style = square;
    let image = Image::of(&plain(series), 1.0);
    assert_eq!((image.width, image.height), (400, 300));
    assert_eq!(image.at(0, 0), [255; 3]);
    let ((x0, y0, x1, y1), count) = image.find(|c| c == [255, 0, 0]).unwrap();
    // The points at 0 and 2 sit 1/22 of the padded range inside the axes.
    let (left, top, right, bottom) = plot_area(&image);
    assert!(count > 1000, "three 20x20 squares, got {count} pixels");
    let (w, h) = ((right - left) as f64, (bottom - top) as f64);
    let expected = [
        left as f64 + w / 22.0 - 10.0,
        top as f64 + h / 22.0 - 10.0,
        right as f64 - w / 22.0 + 10.0,
        bottom as f64 - h / 22.0 + 10.0,
    ];
    for (got, want) in [x0, y0, x1, y1].into_iter().zip(expected) {
        assert!(
            (got as f64 - want).abs() < 2.0,
            "{:?} vs {expected:?}",
            (x0, y0, x1, y1)
        );
    }
}

#[test]
fn lines_opacity_and_text_reach_the_pixels() {
    let style = Style::new("#0000ff").line_width(9.0).alpha(0.5);
    let flat = Series::new(vec![0.0, 1.0], vec![3.0, 3.0], "flat").style(style);
    let mut figure = plain(flat);
    figure.title("Title").labels("", "up");
    let image = Image::of(&figure, 1.0);
    // Half blue over white, nine pixels high.
    let ((x0, y0, x1, y1), _) = image.find(|c| c == [128, 128, 255]).unwrap();
    assert!(
        (8..=9).contains(&(y1 - y0 + 1)),
        "line height {}",
        y1 - y0 + 1
    );
    assert!(x1 - x0 > 250);
    // The title and both tick rows are there; the corner stays empty.
    assert!(image.ink(150..250, 5..40) > 50, "no title");
    let (left, _, right, bottom) = plot_area(&image);
    assert!(
        image.ink(left..right, bottom + 8..bottom + 22) > 50,
        "no x tick labels"
    );
    assert!(image.ink(28..left - 6, 30..bottom) > 50, "no y tick labels");
    assert_eq!(image.ink(350..400, 0..20), 0);
}

#[test]
fn scale_multiplies_the_resolution() {
    let figure = plain(Series::new(vec![0.0, 1.0], vec![0.0, 1.0], "a"));
    let (one, two) = (Image::of(&figure, 1.0), Image::of(&figure, 2.0));
    assert_eq!((two.width, two.height), (800, 600));
    let (a, b) = (plot_area(&one), plot_area(&two));
    assert!(
        a.0.abs_diff(b.0 / 2) <= 1 && a.3.abs_diff(b.3 / 2) <= 1,
        "{a:?} {b:?}"
    );
    // Odd and fractional sizes round to whole pixels.
    let odd = Image::of(&figure, 0.333);
    assert_eq!((odd.width, odd.height), (133, 100));
}

#[test]
fn unusable_figures_are_errors() {
    let figure = plain(Series::new(vec![0.0, 1.0], vec![0.0, 1.0], "a"));
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e9] {
        assert!(
            matches!(to_png(&figure, scale), Err(PlotError::InvalidData(_))),
            "{scale}"
        );
    }
    assert!(to_png(&Figure::new("empty"), 1.0).is_err());
    let nan = plain(Series::new(vec![f64::NAN], vec![1.0], "nan"));
    assert!(to_png(&nan, 1.0).is_err());
    // A colour the renderer does not know is named, not replaced by black.
    let odd = Series::new(vec![0.0, 1.0], vec![0.0, 1.0], "a").style(Style::new("blurple"));
    let error = to_png(&plain(odd), 1.0).unwrap_err().to_string();
    assert!(error.contains("blurple"), "{error}");
}

#[test]
fn one_point_and_every_marker_can_be_saved() {
    for marker in ["o", "s", "^", "v", "+", "x", "?"] {
        let mut series = Series::scatter(vec![5.0], vec![5.0], marker);
        series.style = Style {
            marker: marker.into(),
            marker_size: 16.0,
            ..Style::new("#00aa00")
        };
        let image = Image::of(&plain(series), 1.0);
        let green = |c: [u8; 3]| c[1] > c[0].saturating_add(80);
        let (area, count) = image.find(green).expect(marker);
        let (left, top, right, bottom) = plot_area(&image);
        assert!(
            (area.0 + area.2).abs_diff(left + right) <= 4,
            "{marker}: {area:?}"
        );
        assert!(
            (area.1 + area.3).abs_diff(top + bottom) <= 4,
            "{marker}: {area:?}"
        );
        assert!(count >= 8, "{marker}: {count}");
    }
}

#[test]
fn save_picks_the_format_from_the_extension() {
    let dir = tempfile::tempdir().unwrap();
    let mut plot = cv_plot::Plot::new("t");
    plot.add_series(&[0.0, 1.0], &[1.0, 0.0], "a");
    for (name, start) in [
        ("a.PNG", &b"\x89PNG"[..]),
        ("a.svg", &b"<"[..]),
        ("a.html", &b"<!DOCTYPE html>"[..]),
        ("noext", &b"<"[..]),
    ] {
        let path = dir.path().join(name);
        plot.save(path.to_str().unwrap()).unwrap();
        assert!(std::fs::read(&path).unwrap().starts_with(start), "{name}");
    }
    let figure = plain(Series::new(vec![0.0, 1.0], vec![0.0, 1.0], "a"));
    let missing = dir.path().join("nope").join("p.png");
    assert!(matches!(
        save_png(&figure, missing.to_str().unwrap()),
        Err(PlotError::Io(_))
    ));
}

/// Bars that touch must not show the background between them.
#[test]
fn histogram_bars_have_no_seams() {
    let mut figure = Figure::new("").size(400.0, 300.0).grid(false).legend(false);
    let data: Vec<f64> = (0..70).map(|i| f64::from(i % 7)).collect();
    figure.hist(&data, 7, "flat").unwrap();
    figure.subplots[0].series[0].style = Style::new("#ff0000");
    let image = Image::of(&figure, 1.0);
    let ((x0, y0, x1, y1), count) = image.find(|c| c == [255, 0, 0]).unwrap();
    assert_eq!(count, (x1 - x0 + 1) * (y1 - y0 + 1));
}

/// Median time of `to_png` for a line of a million points and for a full-size
/// heatmap.
#[test]
#[ignore = "timing"]
fn time_to_png() {
    let n = 1_000_000;
    let x: Vec<f64> = (0..n).map(f64::from).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|x| (x * 1e-4).sin() + 0.1 * (x * 1.7).sin())
        .collect();
    let mut line = Figure::new("line").size(800.0, 600.0);
    line.add_series(&x, &y, "a");
    let mut small = Figure::new("small").size(800.0, 600.0);
    small.add_series(&x[..100], &y[..100], "a");
    let mut heatmap = Figure::new("heatmap").size(800.0, 600.0);
    heatmap.imshow(cv_plot::Heatmap::new(&y[..480 * 640], 480, 640).unwrap());
    for (name, figure) in [
        ("100 points", small),
        ("1M points", line),
        ("480x640 map", heatmap),
    ] {
        let mut times: Vec<f64> = (0..9)
            .map(|_| {
                let start = std::time::Instant::now();
                std::hint::black_box(to_png(&figure, 1.0).unwrap());
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!("{name}: {:.1} ms", times[4]);
    }
}
