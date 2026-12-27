//! What the filters and warps need to treat images of any channel count alike:
//! interleaved on the CPU, planar tensors on the GPU.

use crate::{BorderMode, Sample};
use cv_core::{CpuTensor, TensorShape};
use image::{ImageBuffer, Pixel};

/// An image with interleaved channels.
pub(crate) type Image<P> = ImageBuffer<P, Vec<<P as Pixel>::Subpixel>>;

/// The interleaved `samples` of a `width x height` image as `C x H x W` planes,
/// the layout of the GPU operations.
pub(crate) fn to_planes<S, T>(
    samples: &[S],
    (width, height): (u32, u32),
) -> cv_hal::Result<CpuTensor<T>>
where
    S: Copy + Into<T>,
    T: Copy + std::fmt::Debug + 'static,
{
    let area = width as usize * height as usize;
    let channels = samples.len() / area.max(1);
    let mut data = Vec::with_capacity(samples.len());
    for c in 0..channels {
        let plane = samples.iter().skip(c).step_by(channels);
        data.extend(plane.map(|&v| v.into()));
    }
    CpuTensor::from_vec(
        data,
        TensorShape::new(channels, height as usize, width as usize),
    )
    .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))
}

/// Interleave `C x H x W` planes, converting each value with `convert`.
pub(crate) fn from_planes<P: Pixel<Subpixel: Sample>, T: Copy>(
    planes: &[T],
    width: u32,
    height: u32,
    convert: impl Fn(T) -> P::Subpixel,
) -> cv_hal::Result<Image<P>> {
    let channels = usize::from(P::CHANNEL_COUNT);
    let area = width as usize * height as usize;
    if planes.len() != area * channels {
        return Err(cv_hal::Error::MemoryError(
            "Failed to create image from tensor".into(),
        ));
    }
    let mut out = Image::<P>::new(width, height);
    for (c, plane) in planes.chunks_exact(area.max(1)).enumerate() {
        for (out, &v) in out.iter_mut().skip(c).step_by(channels).zip(plane) {
            *out = convert(v);
        }
    }
    Ok(out)
}

/// Round halves to even and saturate, as OpenCV stores a float in a byte. NaN
/// gives 0.
#[inline(always)]
pub(crate) fn round_to_u8(v: f32) -> u8 {
    // Adding 1.5 * 2^23 leaves the rounded value in the lowest bits, without
    // the library call `round_ties_even` is on targets such as SSE2.
    (v.clamp(0.0, 255.0) + 12_582_912.0).to_bits() as u8
}

/// Source index of the coordinate `coord` on an axis of `len` pixels, `None`
/// where a constant border supplies the value.
#[inline]
pub(crate) fn map_coord<T>(coord: isize, len: usize, mode: BorderMode<T>) -> Option<usize> {
    let n = len as isize;
    if 0 <= coord && coord < n {
        return Some(coord as usize);
    }
    if n <= 0 {
        return None;
    }
    // `coord` modulo `period`, without a division next to the image.
    let wrap = |period: isize| match coord {
        c if -period <= c && c < 0 => c + period,
        c if 0 <= c && c < period => c,
        c => c.rem_euclid(period),
    };
    let c = match mode {
        BorderMode::Constant(_) => return None,
        BorderMode::Replicate => coord.clamp(0, n - 1),
        BorderMode::Wrap => wrap(n),
        BorderMode::Reflect => {
            let c = wrap(2 * n);
            if c < n { c } else { 2 * n - 1 - c }
        }
        BorderMode::Reflect101 if n == 1 => 0,
        BorderMode::Reflect101 => {
            let c = wrap(2 * n - 2);
            if c < n { c } else { 2 * n - 2 - c }
        }
    };
    Some(c as usize)
}

/// Value of the pixels [`map_coord`] has no index for.
pub(crate) fn border_value<T: Default>(border: BorderMode<T>) -> T {
    match border {
        BorderMode::Constant(v) => v,
        _ => T::default(),
    }
}

/// One padded row: `before` pixels, the pixels of a row, and more pixels. An
/// axis map gives the columns, `None` standing for a constant border.
pub(crate) struct RowPadding<S> {
    columns: Vec<Option<usize>>,
    before: usize,
    width: usize,
    channels: usize,
    border: BorderMode<S>,
}

impl<S: Copy + Default> RowPadding<S> {
    pub(crate) fn new(
        width: usize,
        channels: usize,
        before: usize,
        after: usize,
        border: BorderMode<S>,
    ) -> Self {
        RowPadding {
            columns: (0..before + width + after)
                .map(|x| map_coord(x as isize - before as isize, width, border))
                .collect(),
            before,
            width,
            channels,
            border,
        }
    }

    /// Samples in a padded row.
    pub(crate) fn row_len(&self) -> usize {
        self.columns.len() * self.channels
    }

    /// Fill `out`, of [`Self::row_len`] samples. `convert` copies the row.
    pub(crate) fn pad<T>(&self, row: &[S], out: &mut [T], convert: impl Fn(&[S], &mut [T]))
    where
        S: Into<T>,
    {
        let (before, rest) = out.split_at_mut(self.before * self.channels);
        let (inside, after) = rest.split_at_mut(self.width * self.channels);
        convert(row, inside);
        self.pad_ends(row, before, &self.columns[..self.before]);
        self.pad_ends(row, after, &self.columns[self.before + self.width..]);
    }

    fn pad_ends<T>(&self, row: &[S], out: &mut [T], columns: &[Option<usize>])
    where
        S: Into<T>,
    {
        for (out, column) in out.chunks_exact_mut(self.channels).zip(columns) {
            for (c, out) in out.iter_mut().enumerate() {
                *out = match column {
                    Some(x) => row[x * self.channels + c],
                    None => border_value(self.border),
                }
                .into();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definitions in `cv::BorderTypes`, extended periodically.
    #[test]
    fn coordinates_outside_the_image() {
        let indices = |len: usize, mode: BorderMode| -> Vec<_> {
            (-7..8).map(|x| map_coord(x, len, mode)).collect()
        };
        let some = |v: [usize; 15]| v.map(Some).to_vec();
        for (mode, want) in [
            (
                BorderMode::Replicate,
                [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2],
            ),
            (
                BorderMode::Wrap,
                [2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1],
            ),
            (
                BorderMode::Reflect,
                [0, 0, 1, 2, 2, 1, 0, 0, 1, 2, 2, 1, 0, 0, 1],
            ),
            (
                BorderMode::Reflect101,
                [1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1, 0, 1, 2, 1],
            ),
        ] {
            assert_eq!(indices(3, mode), some(want), "{mode:?}");
            assert_eq!(indices(1, mode), some([0; 15]), "{mode:?}");
            assert_eq!(indices(0, mode), [None; 15], "{mode:?}");
        }
        let constant = indices(1, BorderMode::Constant(3));
        assert_eq!(constant.iter().position(Option::is_some), Some(7));
        assert_eq!(constant.iter().flatten().count(), 1);
    }

    #[test]
    fn round_to_u8_is_round_ties_even() {
        let mut values: Vec<f32> = (-2048..=70_000).map(|i| i as f32 / 256.0).collect();
        values.extend(values.clone().iter().map(|v| v.next_up()));
        values.extend(values.clone().iter().map(|v| v.next_down()));
        values.extend([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, -0.0]);
        for v in values {
            let want = v.round_ties_even().clamp(0.0, 255.0) as u8;
            assert_eq!(round_to_u8(v), want, "{v}");
        }
    }
}
