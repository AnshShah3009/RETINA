//! A splat's colour must depend on the direction it is seen from. The renderer
//! used the DC term only, so a trained cloud came out in the wrong colours.
//!
//! The expected numbers are built from `scipy.special.sph_harm_y` (scipy 1.17):
//! for `m = 0` its real part, for `m > 0` `sqrt(2) Re Y(l, m)`, for `m < 0`
//! `sqrt(2) Im Y(l, |m|)`, in the order `l = 1..3`, `m = -l..l`.

use cv_rendering::gaussian_splatting::{
    Camera, DensificationConfig, DifferentiableRasterizer, Gaussian, GaussianCloud,
    GaussianRasterizer, GaussianTrainer, SphericalHarmonics, TrainingConfig,
};
use nalgebra::{Point3, Vector3, Vector4};

const DIRECTIONS: [([f32; 3], [f32; 15]); 5] = [
    (
        [0.3, -0.5, 0.8],
        [
            0.24678154,
            0.39485046,
            -0.14806892,
            -0.1672268,
            0.44593813,
            0.30251844,
            -0.26756288,
            -0.08918763,
            0.00608198,
            -0.35754594,
            0.52293004,
            0.0800089,
            -0.31375802,
            -0.19069117,
            0.1204232,
        ],
    ),
    (
        [-1.0, 2.0, -0.5],
        [
            -0.42648724,
            -0.10662181,
            0.21324362,
            -0.41620893,
            0.20810446,
            -0.27033563,
            -0.10405223,
            -0.31215669,
            0.09810138,
            0.24029834,
            0.30395602,
            0.22491227,
            -0.15197801,
            0.18022375,
            -0.53955762,
        ],
    ),
    (
        [0.0, 0.0, 1.0],
        [
            0.0, 0.48860251, 0.0, 0.0, 0.0, 0.63078313, 0.0, 0.0, 0.0, 0.0, 0.0, 0.74635267, 0.0,
            0.0, 0.0,
        ],
    ),
    (
        [1.0, 0.0, 0.0],
        [
            0.0,
            0.0,
            -0.48860251,
            0.0,
            0.0,
            -0.31539157,
            0.0,
            0.54627422,
            0.0,
            0.0,
            0.0,
            0.0,
            0.4570458,
            0.0,
            -0.59004359,
        ],
    ),
    (
        [0.0, -3.0, 0.0],
        [
            0.48860251,
            0.0,
            0.0,
            0.0,
            0.0,
            -0.31539157,
            0.0,
            -0.54627422,
            -0.59004359,
            0.0,
            -0.4570458,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    ),
];

#[test]
fn every_basis_function_matches_scipy() {
    for (direction, basis) in DIRECTIONS {
        for (k, want) in basis.into_iter().enumerate() {
            let mut sh = SphericalHarmonics::new(3);
            sh.coeffs[3 * (k + 1) + 1] = 1.0;
            let got = sh.eval(Vector3::from(direction));
            assert!(
                (got.y - want).abs() < 2e-7,
                "{direction:?} basis {k}: {} vs {want}",
                got.y
            );
            assert_eq!((got.x, got.z), (0.0, 0.0));
        }
    }
}

fn coefficients(degree: usize) -> SphericalHarmonics {
    let coeffs = (0..(degree + 1) * (degree + 1))
        .flat_map(|k| (0..3).map(move |c| ((k * 7 + c * 3) % 11) as f32 / 10.0 - 0.5))
        .collect();
    SphericalHarmonics { coeffs, degree }
}

fn splat(position: [f32; 3], harmonics: SphericalHarmonics) -> Gaussian {
    let mut splat = Gaussian::new(
        Point3::from(position),
        Vector3::new(0.2, 0.2, 0.2),
        Vector4::new(0.0, 0.0, 0.0, 1.0),
        Vector3::zeros(),
    )
    .with_opacity(0.9);
    splat.spherical_harmonics = harmonics;
    splat
}

/// A turned and shifted camera, so that mixing up the camera and the world frame
/// or the direction's sign changes the result.
#[test]
fn a_projected_splat_has_the_colour_of_its_world_direction() {
    let rotation = Vector4::new(0.2, -0.3, 0.1, 0.9);
    let camera = Camera::new(Point3::new(1.0, -2.0, 0.5), rotation, 200.0, 160, 120);
    let rasterizer = GaussianRasterizer::new(camera, 16, 16);
    let expected = [
        [-0.5, -0.2, 0.1],
        [-0.7562307, -0.1080566, 0.2616492],
        [-0.7465332, -0.2903558, 0.4653166],
        [-0.4916579, -0.4643529, 0.5462222],
    ];
    for (degree, want) in expected.into_iter().enumerate() {
        let mut cloud = GaussianCloud::new();
        let position = [3.128421, -1.4473684, 2.6010527];
        cloud.push(splat(position, coefficients(degree)));
        let got = rasterizer.project_gaussians(&cloud)[0].color;
        assert!(
            (got - Vector3::from(want)).norm() < 1e-6,
            "degree {degree}: {got:?} vs {want:?}"
        );
        // The pixel under the splat shows it: alpha 0.9 over black.
        let image = rasterizer.rasterize(&cloud);
        let center = image
            .alpha
            .iter()
            .zip(&image.color)
            .max_by(|a, b| a.0.total_cmp(b.0))
            .unwrap();
        assert!((center.1 / *center.0 - got).norm() < 1e-6);
    }
}

/// Coefficients that do not fit the declared degree are used as far as whole
/// bands exist, and never read past the end.
#[test]
fn short_or_oversized_coefficients_do_not_panic() {
    let direction = Vector3::new(0.3, -0.5, 0.8);
    let full = coefficients(3);
    for len in 0..=48 {
        let sh = SphericalHarmonics {
            coeffs: full.coeffs[..len].to_vec(),
            degree: 3,
        };
        let bands = [48, 27, 12]
            .iter()
            .position(|&n| len >= n)
            .map_or(0, |i| 3 - i);
        assert_eq!(sh.evaluated_degree(), bands, "{len} coefficients");
        let want = SphericalHarmonics {
            degree: bands,
            ..sh.clone()
        }
        .eval(direction);
        assert_eq!(sh.eval(direction), want, "{len} coefficients");
    }
    // Bands above the third are stored, but not evaluated.
    let mut high = SphericalHarmonics::new(5);
    high.coeffs[..48].copy_from_slice(&full.coeffs);
    high.coeffs[48..].fill(9.0);
    assert_eq!(high.evaluated_degree(), 3);
    assert_eq!(high.eval(direction), full.eval(direction));
}

/// Training keeps the higher bands and says so; the gradients it does return
/// are those of the rendered image.
#[test]
fn missing_gradients_of_the_higher_bands_are_reported() {
    let camera = Camera::new(
        Point3::origin(),
        Vector4::new(0.0, 0.0, 0.0, 1.0),
        40.0,
        24,
        20,
    );
    let rasterizer = DifferentiableRasterizer::new(camera, Vector3::new(0.1, 0.2, 0.3));
    let mut cloud = GaussianCloud::new();
    cloud.push(splat([0.2, -0.1, 3.0], coefficients(3)));
    cloud.push(splat([-0.3, 0.1, 4.0], coefficients(0)));
    let target = vec![Vector3::new(0.4, 0.5, 0.6); 24 * 20];
    let gradients = rasterizer.backward(&cloud, &rasterizer.render(&cloud), &target);

    let loss = |cloud: &GaussianCloud| {
        f64::from(rasterizer.compute_loss(&rasterizer.render(cloud), &target))
    };
    for i in 0..2 {
        for c in 0..3 {
            let at = |step: f32| {
                let mut moved = GaussianCloud::from_gaussians(cloud.gaussians.clone());
                moved.gaussians[i].spherical_harmonics.coeffs[c] += step;
                loss(&moved)
            };
            let numeric = (at(0.05) - at(-0.05)) / 0.1;
            let analytic = f64::from(gradients[i].color_grad[c]);
            assert!(
                (numeric - analytic).abs() < 1e-4,
                "splat {i}[{c}]: {analytic} {numeric}"
            );
        }
    }

    let before: Vec<f32> = cloud.gaussians[0].spherical_harmonics.coeffs[3..].to_vec();
    let config = TrainingConfig {
        iterations: 5,
        densification: DensificationConfig {
            enabled: false,
            ..Default::default()
        },
        ..Default::default()
    };
    let report = GaussianTrainer::new(rasterizer, config).train_with_report(&mut cloud, &target);
    assert_eq!(report.untrained_harmonics, 1);
    assert!(report.losses[4] < report.losses[0]);
    assert_eq!(cloud.gaussians[0].spherical_harmonics.coeffs[3..], before);
}

#[test]
#[ignore = "timing"]
fn time_projection() {
    let camera = Camera::new(
        Point3::origin(),
        Vector4::new(0.0, 0.0, 0.0, 1.0),
        500.0,
        640,
        480,
    );
    let rasterizer = GaussianRasterizer::new(camera, 16, 16);
    for degree in 0..=3 {
        let gaussians = (0..200_000)
            .map(|i| {
                let t = i as f32 * 0.001;
                splat(
                    [t.sin(), t.cos(), 3.0 + (t * 0.1).sin()],
                    coefficients(degree),
                )
            })
            .collect();
        let cloud = GaussianCloud::from_gaussians(gaussians);
        let mut times: Vec<f64> = (0..9)
            .map(|_| {
                let start = std::time::Instant::now();
                std::hint::black_box(rasterizer.project_gaussians(&cloud));
                start.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!("200k splats, degree {degree}: {:.1} ms", times[4]);
    }
}
