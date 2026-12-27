//! `cv_native.imgproc`: filters, geometric transforms, thresholds, histograms
//! and shape analysis (cv-imgproc).

mod filter;
mod intensity;
mod shape;
mod transform;

use cv_imgproc::{BorderMode, Interpolation};
use image::Primitive;
use pyo3::prelude::*;

use crate::helpers::{choice, sample};

/// Parse the `border` and `border_value` arguments that filters and warps share.
fn border_mode<T: Primitive + std::fmt::Debug>(
    border: &str,
    value: f64,
) -> PyResult<BorderMode<T>> {
    let value = sample("border_value", value)?;
    choice(
        "border",
        border,
        &[
            ("constant", BorderMode::Constant(value)),
            ("replicate", BorderMode::Replicate),
            ("reflect", BorderMode::Reflect),
            ("reflect101", BorderMode::Reflect101),
            ("wrap", BorderMode::Wrap),
        ],
    )
}

const INTERPOLATIONS: &[(&str, Interpolation)] = &[
    ("nearest", Interpolation::Nearest),
    ("linear", Interpolation::Linear),
    ("cubic", Interpolation::Cubic),
    ("area", Interpolation::Area),
    ("lanczos4", Interpolation::Lanczos),
];

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    filter::register(m)?;
    transform::register(m)?;
    intensity::register(m)?;
    shape::register(m)
}
