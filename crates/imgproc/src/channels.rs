//! What the filters and warps need to treat `u8` images of any channel count
//! alike: interleaved on the CPU, planar tensors on the GPU.

use crate::BorderMode;
use cv_core::{CpuTensor, TensorShape};
use image::{ImageBuffer, Pixel};

/// An 8-bit image with interleaved channels.
pub(crate) type Image8<P> = ImageBuffer<P, Vec<u8>>;

/// The image as `C x H x W` planes, the layout of the GPU operations.
pub(crate) fn to_planes<P, T>(image: &Image8<P>) -> cv_hal::Result<CpuTensor<T>>
where
    P: Pixel<Subpixel = u8>,
    T: From<u8> + Copy + std::fmt::Debug + 'static,
{
    let channels = usize::from(P::CHANNEL_COUNT);
    let mut data = Vec::with_capacity(image.as_raw().len());
    for c in 0..channels {
        let plane = image.as_raw().iter().skip(c).step_by(channels);
        data.extend(plane.map(|&v| T::from(v)));
    }
    CpuTensor::from_vec(
        data,
        TensorShape::new(channels, image.height() as usize, image.width() as usize),
    )
    .map_err(|e| cv_hal::Error::RuntimeError(e.to_string()))
}

/// Interleave `C x H x W` planes, converting each value with `to_u8`.
pub(crate) fn from_planes<P: Pixel<Subpixel = u8>, T: Copy>(
    planes: &[T],
    width: u32,
    height: u32,
    to_u8: impl Fn(T) -> u8,
) -> cv_hal::Result<Image8<P>> {
    let channels = usize::from(P::CHANNEL_COUNT);
    let area = width as usize * height as usize;
    if planes.len() != area * channels {
        return Err(cv_hal::Error::MemoryError(
            "Failed to create image from tensor".into(),
        ));
    }
    let mut out = Image8::new(width, height);
    for (c, plane) in planes.chunks_exact(area.max(1)).enumerate() {
        for (out, &v) in out.iter_mut().skip(c).step_by(channels).zip(plane) {
            *out = to_u8(v);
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
pub(crate) fn map_coord(coord: isize, len: usize, mode: BorderMode) -> Option<usize> {
    let n = len as isize;
    if n <= 0 {
        return None;
    }

    match mode {
        BorderMode::Constant(_) => {
            if coord < 0 || coord >= n {
                None
            } else {
                Some(coord as usize)
            }
        }
        BorderMode::Replicate => Some(coord.clamp(0, n - 1) as usize),
        BorderMode::Wrap => {
            let mut c = coord % n;
            if c < 0 {
                c += n;
            }
            Some(c as usize)
        }
        BorderMode::Reflect => {
            if n == 1 {
                return Some(0);
            }
            let period = 2 * n;
            let mut c = coord % period;
            if c < 0 {
                c += period;
            }
            if c >= n {
                c = period - c - 1;
            }
            Some(c as usize)
        }
        BorderMode::Reflect101 => {
            if n == 1 {
                return Some(0);
            }
            let period = 2 * n - 2;
            let mut c = coord % period;
            if c < 0 {
                c += period;
            }
            if c >= n {
                c = period - c;
            }
            Some(c as usize)
        }
    }
}

/// Value of the pixels [`map_coord`] has no index for.
pub(crate) fn border_value(border: BorderMode) -> u8 {
    match border {
        BorderMode::Constant(v) => v,
        _ => 0,
    }
}

/// One padded row: `before` pixels, the pixels of a row, and more pixels. An
/// axis map gives the columns, `None` standing for a constant border.
pub(crate) struct RowPadding {
    columns: Vec<Option<usize>>,
    before: usize,
    width: usize,
    channels: usize,
    border: BorderMode,
}

impl RowPadding {
    pub(crate) fn new(
        width: usize,
        channels: usize,
        before: usize,
        after: usize,
        border: BorderMode,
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

    /// Fill `out`, of [`Self::row_len`] samples.
    pub(crate) fn pad<T: From<u8>>(&self, row: &[u8], out: &mut [T]) {
        let (before, rest) = out.split_at_mut(self.before * self.channels);
        let (inside, after) = rest.split_at_mut(self.width * self.channels);
        for (out, &v) in inside.iter_mut().zip(row) {
            *out = T::from(v);
        }
        self.pad_ends(row, before, &self.columns[..self.before]);
        self.pad_ends(row, after, &self.columns[self.before + self.width..]);
    }

    fn pad_ends<T: From<u8>>(&self, row: &[u8], out: &mut [T], columns: &[Option<usize>]) {
        for (out, column) in out.chunks_exact_mut(self.channels).zip(columns) {
            for (c, out) in out.iter_mut().enumerate() {
                *out = T::from(match column {
                    Some(x) => row[x * self.channels + c],
                    None => border_value(self.border),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
