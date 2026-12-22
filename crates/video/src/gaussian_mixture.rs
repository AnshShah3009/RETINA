//! The model behind [`Mog2`](crate::mog2::Mog2) for colour frames and shadows:
//! Zivkovic, "Improved adaptive Gaussian mixture model for background
//! subtraction" (ICPR 2004), with the shadow test of Prati et al., "Detecting
//! moving shadows" (PAMI 2003).
//!
//! Follows OpenCV's `bgfg_gaussmix2.cpp` (Apache-2.0) step by step, so that
//! the masks are equal.

use crate::Result;
use cv_core::Error;
use rayon::prelude::*;

/// Squared distance, in variances, within which a pixel updates a component.
/// The threshold for the mask is another one.
const FIT_THRESHOLD: f32 = 9.0;
/// Share of the frames a component must win to be kept.
const COMPLEXITY_REDUCTION: f32 = 0.05;
/// A shadow has at least this share of the brightness of the background.
const SHADOW_THRESHOLD: f32 = 0.5;

const BACKGROUND: u8 = 0;
const SHADOW: u8 = 127;
const FOREGROUND: u8 = 255;

/// Settings of [`GaussianMixture::apply`], for values from 0 to 255.
pub(crate) struct Settings {
    pub history: usize,
    pub var_threshold: f32,
    pub background_ratio: f32,
    pub var_init: f32,
    pub var_min: f32,
    pub var_max: f32,
    pub max_components: usize,
    pub detect_shadows: bool,
}

/// What [`Settings`] and the learning rate come to for one frame.
struct Update {
    alpha: f32,
    /// Subtracted from every weight, as a negative number.
    prune: f32,
    settings: Settings,
}

/// Up to `max_components` Gaussians per pixel.
#[derive(Default)]
pub(crate) struct GaussianMixture {
    /// Channels, height, width and components of the arrays.
    shape: [usize; 4],
    frames: usize,
    /// Components in use, per pixel.
    used: Vec<u8>,
    /// Weight, variance and mean of every component, heaviest first.
    components: Vec<f32>,
}

impl GaussianMixture {
    /// Update the model with a frame of `channels x height x width` planes,
    /// and return the mask. A negative or NaN `learning_rate` is automatic.
    pub(crate) fn apply(
        &mut self,
        frame: &[u8],
        [channels, height, width]: [usize; 3],
        learning_rate: f32,
        settings: Settings,
    ) -> Result<Vec<u8>> {
        let update = match channels {
            1 => update_row::<3>,
            2 => update_row::<4>,
            3 => update_row::<5>,
            4 => update_row::<6>,
            _ => {
                return Err(Error::InvalidInput(format!(
                    "Mog2 takes frames of 1 to 4 channels, not {channels}"
                )));
            }
        };
        let area = height * width;
        if area == 0 {
            return Ok(Vec::new());
        }

        let shape = [channels, height, width, settings.max_components];
        if self.frames == 0 || learning_rate >= 1.0 || self.shape != shape {
            self.shape = shape;
            self.frames = 0;
            self.used = vec![0; area];
            self.components = vec![0.0; area * settings.max_components * (channels + 2)];
        }
        self.frames += 1;
        let rate = if learning_rate >= 0.0 && self.frames > 1 {
            f64::from(learning_rate)
        } else {
            1.0 / settings.history.min(2 * self.frames).max(1) as f64
        };
        let parameters = Update {
            alpha: rate as f32,
            prune: (-rate * f64::from(COMPLEXITY_REDUCTION)) as f32,
            settings,
        };

        let mut mask = vec![0; area];
        let row_len = self.components.len() / height;
        mask.par_chunks_mut(width)
            .zip(self.used.par_chunks_mut(width))
            .zip(self.components.par_chunks_mut(row_len))
            .enumerate()
            .for_each(|(y, ((mask, used), components))| {
                update(
                    &parameters,
                    &frame[y * width..],
                    area,
                    mask,
                    used,
                    components,
                );
            });
        Ok(mask)
    }
}

/// One row. A component is `[weight, variance, mean...]`, `N` values, and
/// `frame` starts at the row in the first plane; the next plane follows after
/// `area` values.
fn update_row<const N: usize>(
    update: &Update,
    frame: &[u8],
    area: usize,
    mask: &mut [u8],
    used: &mut [u8],
    components: &mut [f32],
) {
    let components = components
        .as_chunks_mut::<N>()
        .0
        .chunks_exact_mut(update.settings.max_components);
    for (x, ((mask, used), components)) in mask.iter_mut().zip(used).zip(components).enumerate() {
        let mut pixel = [0.0; N];
        for (c, v) in pixel[2..].iter_mut().enumerate() {
            *v = f32::from(frame[c * area + x]);
        }
        *mask = update_pixel(update, &pixel, used, components);
    }
}

/// Update the components of one pixel, return its mask value. The first two
/// values of `pixel` are not used.
#[inline]
fn update_pixel<const N: usize>(
    update: &Update,
    pixel: &[f32; N],
    used: &mut u8,
    components: &mut [[f32; N]],
) -> u8 {
    let Update {
        alpha,
        prune,
        settings,
    } = update;
    let (alpha, prune) = (*alpha, *prune);
    let mut count = usize::from(*used);
    let mut background = false;
    let mut fits = false;
    let mut total = 0.0;

    let mut i = 0;
    while i < count {
        let mut weight = (1.0 - alpha) * components[i][0] + prune;
        // Where the component is after it was sorted.
        let mut place = i;
        if !fits {
            let component = &mut components[i];
            let variance = component[1];
            let mut difference = [0.0; N];
            let mut distance = 0.0;
            for c in 2..N {
                difference[c] = component[c] - pixel[c];
                distance += difference[c] * difference[c];
            }
            if total < settings.background_ratio && distance < settings.var_threshold * variance {
                background = true;
            }
            if distance < FIT_THRESHOLD * variance {
                fits = true;
                weight += alpha;
                let k = alpha / weight;
                for c in 2..N {
                    component[c] -= k * difference[c];
                }
                let variance = variance + k * (distance - variance);
                component[1] = variance.max(settings.var_min).min(settings.var_max);
                while place > 0 && weight >= components[place - 1][0] {
                    components.swap(place, place - 1);
                    place -= 1;
                }
            }
        }
        if weight < -prune {
            weight = 0.0;
            count -= 1;
        }
        components[place][0] = weight;
        total += weight;
        i += 1;
    }

    let scale = if total.abs() > f32::EPSILON {
        1.0 / total
    } else {
        0.0
    };
    for component in &mut components[..count] {
        component[0] *= scale;
    }

    if !fits && alpha > 0.0 {
        // A new component, in place of the lightest one if there is no room.
        if count < components.len() {
            count += 1;
        }
        let mut place = count - 1;
        components[place] = *pixel;
        components[place][1] = settings.var_init;
        if count == 1 {
            components[place][0] = 1.0;
        } else {
            components[place][0] = alpha;
            for component in &mut components[..place] {
                component[0] *= 1.0 - alpha;
            }
        }
        while place > 0 && alpha >= components[place - 1][0] {
            components.swap(place, place - 1);
            place -= 1;
        }
    }

    *used = count as u8;
    if background {
        BACKGROUND
    } else if settings.detect_shadows && is_shadow(settings, pixel, &components[..count]) {
        SHADOW
    } else {
        FOREGROUND
    }
}

/// Whether `pixel` is a darker version of the background, of the same colour.
fn is_shadow<const N: usize>(
    settings: &Settings,
    pixel: &[f32; N],
    components: &[[f32; N]],
) -> bool {
    let mut total = 0.0;
    for component in components {
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        for c in 2..N {
            numerator += pixel[c] * component[c];
            denominator += component[c] * component[c];
        }
        if denominator == 0.0 {
            return false;
        }
        if numerator <= denominator && numerator >= SHADOW_THRESHOLD * denominator {
            // The brightness, as a share of the background's.
            let brightness = numerator / denominator;
            let mut distance = 0.0;
            for c in 2..N {
                let d = brightness * component[c] - pixel[c];
                distance += d * d;
            }
            if distance < settings.var_threshold * component[1] * brightness * brightness {
                return true;
            }
        }
        total += component[0];
        if total > settings.background_ratio {
            return false;
        }
    }
    false
}
