//! `Plot3D` has to show the cloud it is given, wherever and however large it is.

use cv_plot::PlotError;
use cv_plot::style::Color;
use cv_plot::three_d::{Plot3D, PointCloud3D};

fn cloud(points: &[[f64; 3]]) -> PointCloud3D {
    let mut pc = PointCloud3D::new("c");
    for &[x, y, z] in points {
        pc.add_point(x, y, z);
    }
    pc
}

fn plot(points: &[[f64; 3]]) -> Plot3D {
    Plot3D::new().add_point_cloud(cloud(points))
}

/// The unit tetrahedron, scaled and then shifted.
fn tetrahedron(scale: f64, shift: [f64; 3]) -> Vec<[f64; 3]> {
    [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
        .iter()
        .map(|p| std::array::from_fn(|i| p[i] * scale + shift[i]))
        .collect()
}

/// Centres of the circles of an SVG.
fn circles(svg: &str) -> Vec<(f64, f64)> {
    let attr = |line: &str, name: &str| -> f64 {
        let start = line.find(name).expect("attribute") + name.len();
        let end = start + line[start..].find('"').expect("quote");
        line[start..end].parse().expect("a number")
    };
    svg.lines()
        .filter(|l| l.contains("<circle"))
        .map(|l| (attr(l, " cx=\""), attr(l, " cy=\"")))
        .collect()
}

/// Arguments of the first call of `name` in the page.
fn call(html: &str, name: &str) -> Vec<f64> {
    let start = html.find(&format!("{name}(")).expect(name) + name.len() + 1;
    let end = start + html[start..].find(')').expect("closing bracket");
    html[start..end]
        .split(',')
        .map(|v| match v.trim().split_once('/') {
            Some((a, b)) => a.parse::<f64>().unwrap() / b.parse::<f64>().unwrap(),
            None => v.trim().parse().expect("a number"),
        })
        .collect()
}

fn assert_same_view(a: &str, b: &str, what: &str) {
    let (a, b) = (circles(a), circles(b));
    assert_eq!(a.len(), b.len(), "{what}");
    for (p, q) in a.iter().zip(&b) {
        let distance = (p.0 - q.0).hypot(p.1 - q.1);
        assert!(distance < 0.25, "{what}: {p:?} vs {q:?}");
    }
}

/// The view is fitted to the data, so neither its place nor its size matters.
/// A cloud five units in front of a camera used to lie off the canvas, and one
/// of 1 cm was a single dot.
#[test]
fn the_svg_view_follows_the_data() {
    let unit = plot(&tetrahedron(1.0, [0.0; 3])).to_svg();
    let points = circles(&unit);
    assert_eq!(points.len(), 4);
    for (x, y) in &points {
        assert!((0.0..=800.0).contains(x) && (0.0..=600.0).contains(y));
    }
    let spread = |axis: fn(&(f64, f64)) -> f64| {
        let values = points.iter().map(axis);
        values.clone().fold(f64::MIN, f64::max) - values.fold(f64::MAX, f64::min)
    };
    // 0.8 x 600 px is the frame of the whole box.
    let largest = spread(|p| p.0).max(spread(|p| p.1));
    assert!((240.0..=480.0).contains(&largest), "{largest}");

    for (scale, shift) in [
        (1.0, [0.0, 0.0, 5.0]),
        (1.0, [-300.0, 20.0, 1000.0]),
        (0.01, [0.0; 3]),
        (0.01, [0.5, 0.5, 2.0]),
        (1000.0, [0.0; 3]),
    ] {
        let svg = plot(&tetrahedron(scale, shift)).to_svg();
        assert_same_view(&svg, &unit, &format!("scale {scale}, shift {shift:?}"));
    }
}

/// Points that differ by rounding are one point, as on the axes of a 2D plot. The
/// view used to be fitted to the last bit, which put them 150 px beside the middle.
#[test]
fn positions_equal_up_to_rounding_are_one_point() {
    let ulp = |v: f64, n: u64| f64::from_bits(v.to_bits() + n);
    for (x, z) in [(1.0, 5.0), (1e6, 126.92), (0.3, 1e9)] {
        let svg = plot(&[[x, 0.0, z], [ulp(x, 1), 0.0, ulp(z, 1)]]).to_svg();
        for (cx, cy) in circles(&svg) {
            assert!((cx - 400.0).hypot(cy - 300.0) < 0.2, "{x}, {z}: {cx}, {cy}");
        }
    }
    // A few more steps apart, they are drawn apart and on the canvas.
    let svg = plot(&[[1e6, -2e6, 5e6], [1e6, -2e6, ulp(5e6, 40)]]).to_svg();
    let ends = circles(&svg);
    for (cx, cy) in &ends {
        assert!((0.0..=800.0).contains(cx) && (0.0..=600.0).contains(cy));
    }
    assert!((ends[0].0 - ends[1].0).abs() > 100.0, "{ends:?}");
}

/// Axes and grid belong to the data too: every line ends inside the canvas.
#[test]
fn axes_and_grid_stay_on_the_canvas() {
    for (scale, shift) in [
        (1.0, [0.0; 3]),
        (1.0, [-0.5; 3]),
        (1.0, [-1.0; 3]),
        (0.01, [0.0, 0.0, 5.0]),
        (200.0, [1e4, -1e4, 0.0]),
    ] {
        let svg = plot(&tetrahedron(scale, shift)).to_svg();
        let mut lines = 0;
        for line in svg.lines().filter(|l| l.contains("<line")) {
            lines += 1;
            let mut ends = Vec::new();
            for (name, limit) in [("x1", 800.0), ("y1", 600.0), ("x2", 800.0), ("y2", 600.0)] {
                let needle = format!(" {name}=\"");
                let start = line.find(&needle).unwrap() + needle.len();
                let end = start + line[start..].find('"').unwrap();
                let v: f64 = line[start..end].parse().unwrap();
                assert!((0.0..=limit).contains(&v), "{shift:?}: {line}");
                ends.push(v);
            }
            assert!(
                (ends[0] - ends[2]).hypot(ends[1] - ends[3]) > 20.0,
                "{line}"
            );
        }
        assert_eq!(lines, 13, "10 grid lines and 3 axes");
    }
}

/// The viewer holds the points relative to the centre of the cloud and looks at
/// that centre. The camera looked at the origin, which left a cloud elsewhere
/// behind it, and its fixed clip planes cut off small and large clouds.
#[test]
fn the_html_camera_frames_the_data() {
    for (scale, shift) in [
        (1.0, [0.0; 3]),
        (1.0, [0.0, 0.0, 5.0]),
        (0.01, [0.0, 0.0, 5.0]),
        (1e-6, [0.0; 3]),
        (1000.0, [4e6, 5e6, 0.0]),
    ] {
        let html = plot(&tetrahedron(scale, shift)).to_html();
        let centre = call(&html, "const center = new THREE.Vector3");
        for i in 0..3 {
            let want = shift[i] + 0.5 * scale;
            assert!((centre[i] - want).abs() < 1e-9 * want.abs().max(scale));
        }
        assert_eq!(call(&html, "camera.lookAt"), [0.0; 3]);
        // 2.5 times the size along (sin 45 cos 30, sin 30, cos 45 cos 30).
        let eye = call(&html, "camera.position.set");
        for (got, want) in eye.iter().zip([0.612372436, 0.5, 0.612372436]) {
            assert!((got / (2.5 * scale) - want).abs() < 1e-6, "{eye:?}");
        }
        let lens = call(&html, "new THREE.PerspectiveCamera");
        assert!((lens[1] - 4.0 / 3.0).abs() < 1e-12);
        assert!(
            lens[2] > 0.0 && lens[2] < scale && lens[3] > 4.0 * scale,
            "{lens:?}"
        );
        // `point_size` is in pixels; the default attenuation makes it a size in
        // the units of the data.
        assert!(html.contains("sizeAttenuation: false"));
    }
}

/// One missing depth used to print `x:inf`, an undefined name that stopped the
/// script, and to turn every coordinate of the SVG into `NaN`.
#[test]
fn points_without_a_position_are_left_out() {
    let finite = [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]];
    for bad in [
        [f64::INFINITY, 0.0, 0.0],
        [0.0, f64::NEG_INFINITY, 0.0],
        [0.0, 0.0, f64::NAN],
        [1e300, 0.0, 0.0], // beyond the 32-bit floats of WebGL
    ] {
        let mut pc = PointCloud3D::new("c");
        pc.add_colored_points(
            &[finite[0][0], bad[0], finite[1][0]],
            &[finite[0][1], bad[1], finite[1][1]],
            &[finite[0][2], bad[2], finite[1][2]],
            &[Color::red(), Color::green(), Color::blue()],
        );
        assert_eq!(pc.bounding_box(), (0.0, 1.0, 0.0, 1.0, 0.0, 1.0));
        let plot = Plot3D::new().add_point_cloud(pc);
        let svg = plot.to_svg();
        assert!(!svg.contains("NaN") && !svg.contains("inf"), "{bad:?}");
        let clean = Plot3D::new().add_point_cloud(cloud(&finite)).to_svg();
        assert_same_view(&svg, &clean, &format!("{bad:?}"));

        let html = plot.to_html();
        assert!(html.contains("const points = [{x:0,y:0,z:0},{x:1,y:1,z:1},];"));
        let colors: Vec<String> = [Color::red(), Color::blue()]
            .iter()
            .map(|c| format!("[{},{},{}],", c.0, c.1, c.2))
            .collect();
        assert!(html.contains(&format!("const colors = [{}];", colors.concat())));
    }

    let mut pc = cloud(&[[0.0, 0.0, 1.0], [0.0, 0.0, f64::INFINITY], [0.0, 0.0, 3.0]]);
    pc.colorize_by_depth();
    let [near, far] = [Color::from_depth(0.0), Color::from_depth(1.0)];
    assert_eq!(pc.points[0].color.to_hex(), near.to_hex());
    assert_eq!(pc.points[2].color.to_hex(), far.to_hex());

    // A point that is not drawn does not stretch the colours of the others.
    let mut pc = cloud(&[[0.0, 0.0, 1.0], [f64::NAN, 0.0, 9.0], [0.0, 0.0, 3.0]]);
    pc.points.push(cloud(&[[0.0, 0.0, 1e300]]).points.remove(0));
    pc.colorize_by_depth();
    assert_eq!(pc.points[0].color.to_hex(), near.to_hex());
    assert_eq!(pc.points[2].color.to_hex(), far.to_hex());
}

/// An empty cloud next to a real one stood for a box of its own.
#[test]
fn an_empty_cloud_does_not_change_the_view() {
    let points = tetrahedron(1.0, [0.0, 0.0, 50.0]);
    let alone = plot(&points).to_svg();
    let both = plot(&points)
        .add_point_cloud(PointCloud3D::new("empty"))
        .to_svg();
    assert_same_view(&alone, &both, "with an empty cloud");
}

#[test]
fn unusable_plots_are_errors_and_leave_no_file() {
    let good = || plot(&[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]);
    let mut huge = PointCloud3D::new("c");
    huge.add_point(0.0, 0.0, 0.0);
    huge.points[0].size = f64::INFINITY;
    for (i, plot) in [
        plot(&[[f64::NAN, 0.0, 0.0]]),
        good().size(0.0, 0.0),
        good().size(-800.0, 600.0),
        good().size(f64::NAN, 600.0),
        good().size(800.0, f64::INFINITY),
        good().camera_angle(f64::NAN, 0.0),
        good().point_size(f64::INFINITY),
        Plot3D::new().add_point_cloud(huge),
    ]
    .iter()
    .enumerate()
    {
        let path = std::env::temp_dir().join(format!("cv_plot_3d_{}_{i}", std::process::id()));
        let name = path.to_str().unwrap();
        for result in [plot.save_svg(name), plot.save_html(name)] {
            assert!(matches!(result, Err(PlotError::InvalidData(_))), "case {i}");
            assert!(!path.exists(), "case {i} left a file");
        }
    }
}

/// `color` sets the colour of the cloud, not only of the points it has so far.
#[test]
fn the_cloud_colour_holds_for_points_added_later() {
    let mut pc = PointCloud3D::new("c").color(Color::red());
    pc.add_points(&[0.0], &[0.0], &[0.0]);
    pc.add_point(1.0, 1.0, 1.0);
    pc.add_points_with_normals(&[2.0], &[2.0], &[2.0], &[0.0], &[0.0], &[1.0]);
    assert_eq!(pc.points.len(), 3);
    for point in &pc.points {
        assert_eq!(point.color.to_hex(), Color::red().to_hex());
    }
}
