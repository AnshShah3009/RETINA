//! CubeCL image geometry and per-pixel operations.
//!
//! The CubeCL counterparts of the [`ComputeContext`](crate::context::ComputeContext)
//! operations `cvt_color`, `threshold`, `resize`, `resize_with`, `warp`,
//! `remap`, `undistort`, `morphology`, `pyramid_down` and `convolve_2d`, with
//! the results of the CPU backend where it implements the operation and of
//! OpenCV where it does not.
//!
//! # Conventions
//!
//! Images are `f32` tensors, `[height, width]` or planar
//! `[channels, height, width]`, and every plane is processed on its own. An
//! input whose rows are padded is packed first, and every output is packed.
//! An empty image gives an empty result, or an error where the CPU backend
//! gives one. Sizes passed beside a tensor are `(width, height)`, as in
//! `ComputeContext`.

use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::context::{ColorConversion, Interpolation, ThresholdType};
use crate::gpu_kernels::cubecl_advanced::AdvancedContext;
use crate::gpu_kernels::cubecl_proto as proto;

use proto::{CUBE_DIM, cubes_for, f32_storage};

// ============================================================================
// Shared helpers
// ============================================================================

/// `(planes, height, width)` of a `[height, width]` image or a planar
/// `[channels, height, width]` one, any of them possibly zero.
fn image_shape(tensor: &TensorHandle, what: &str) -> crate::Result<(usize, usize, usize)> {
    let (c, h, w) = match tensor.shape()[..] {
        [h, w] => (1, h, w),
        [c, h, w] => (c, h, w),
        _ => {
            return Err(crate::Error::InvalidInput(format!(
                "{what} must be [height, width] or [channels, height, width], got {:?}",
                tensor.shape()
            )));
        }
    };
    check_len(&[c, h, w], what)?;
    Ok((c, h, w))
}

/// Errors when a tensor of `shape` has more elements than the kernels can
/// index, which they do with `i32`.
fn check_len(shape: &[usize], what: &str) -> crate::Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |len, &n| len.checked_mul(n))
        .filter(|&len| len <= i32::MAX as usize)
        .ok_or_else(|| {
            crate::Error::InvalidInput(format!("{what} has too many elements: {shape:?}"))
        })
}

// ============================================================================
// Colour conversion and threshold
// ============================================================================

/// What [`threshold`] writes for a pixel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Pick {
    Zero,
    Value,
    Threshold,
    Max,
}

/// Maps `f32` bits to integers in the order of the values: -0 equals +0, and
/// a NaN is 0, below negative infinity.
fn order_key(bits: u32) -> u32 {
    let magnitude = bits & 0x7fff_ffff;
    if magnitude > 0x7f80_0000 {
        0
    } else if bits >> 31 != 0 {
        0x8000_0000 - magnitude
    } else {
        0x8000_0000 + magnitude
    }
}

mod pixel {
    use super::*;

    /// Threshold on the bit patterns of the values.
    ///
    /// A float comparison would let the device flush a subnormal to zero, and
    /// a load or store of the bits is not arithmetic, so what passes through
    /// passes unchanged, NaN payloads included. `thresh_key` is
    /// [`order_key`](super::order_key) of the threshold.
    #[cube(launch_unchecked)]
    pub fn threshold_kernel(
        input: &Tensor<u32>,
        output: &mut Tensor<u32>,
        n: usize,
        thresh: u32,
        thresh_key: u32,
        max_value: u32,
        #[comptime] above: Pick,
        #[comptime] below: Pick,
    ) {
        let i = ABSOLUTE_POS;
        if i >= n {
            terminate!();
        }
        let v = input[i];
        let magnitude = v & 0x7fff_ffffu32;
        // Wrapping, but only for a NaN, which the comparison excludes.
        let key = select(
            v >= 0x8000_0000u32,
            0x8000_0000u32 - magnitude,
            0x8000_0000u32 + magnitude,
        );
        let is_above = magnitude <= 0x7f80_0000u32 && key > thresh_key;
        output[i] = select(
            is_above,
            picked(v, thresh, max_value, above),
            picked(v, thresh, max_value, below),
        );
    }

    #[cube]
    fn picked(value: u32, thresh: u32, max_value: u32, #[comptime] pick: Pick) -> u32 {
        match pick {
            Pick::Zero => 0u32,
            Pick::Value => value,
            Pick::Threshold => thresh,
            Pick::Max => max_value,
        }
    }

    /// The IEEE product of `w` and `x`, all as bits, rounded to nearest even
    /// and subnormal where it should be.
    ///
    /// `w` is a positive normal number below 1, so nothing overflows. A float
    /// multiplication would be open to fusion with the addition that uses it,
    /// which rounds once instead of twice, and to a device that flushes
    /// subnormals.
    #[cube]
    fn mul_bits(w: u32, x: u32) -> u32 {
        let sign = x & 0x8000_0000u32;
        let ex = (x >> 23u32) & 0xffu32;
        let fx = x & 0x7f_ffffu32;
        let mut product = sign;
        if ex == 0xffu32 {
            // Infinity, or a NaN made quiet.
            product = select(fx != 0u32, x | 0x40_0000u32, x);
        } else if x != sign {
            // x = mx * 2^(bx - 150) and w = mw * 2^(ew - 150).
            let mx = select(ex == 0u32, fx, fx | 0x80_0000u32);
            let bx = max(ex, 1u32);
            let mw = (w & 0x7f_ffffu32) | 0x80_0000u32;
            let ew = (w >> 23u32) & 0xffu32;
            let lo = mw * mx;
            let hi = mw.mul_hi(mx);
            // The leading bit of the 48-bit product, 23 or above.
            let top = select(
                hi != 0u32,
                63i32 - hi.leading_zeros() as i32,
                31i32 - lo.leading_zeros() as i32,
            );
            // The product is hi:lo * 2^k, with this exponent field if normal.
            let k = bx as i32 + ew as i32 - 300i32;
            let eb = top + k + 127i32;
            // Bits below the result's last place: down to 24 significant bits
            // when normal, down to a multiple of 2^-149 when subnormal.
            let shift = select(eb < 1i32, -(k + 149i32), top - 23i32);
            // Further down it is less than half the smallest subnormal.
            if shift <= 49i32 {
                let s = shift as u32;
                let mut q = lo;
                let mut round_bit = 0u32;
                let mut sticky = false;
                if s > 0u32 && s < 32u32 {
                    q = (lo >> s) | (hi << (32u32 - s));
                    round_bit = (lo >> (s - 1u32)) & 1u32;
                    sticky = (lo & ((1u32 << (s - 1u32)) - 1u32)) != 0u32;
                } else if s == 32u32 {
                    q = hi;
                    round_bit = lo >> 31u32;
                    sticky = (lo & 0x7fff_ffffu32) != 0u32;
                } else if s > 32u32 {
                    q = hi >> (s - 32u32);
                    round_bit = (hi >> (s - 33u32)) & 1u32;
                    sticky = lo != 0u32 || (hi & ((1u32 << (s - 33u32)) - 1u32)) != 0u32;
                }
                let odd = (q & 1u32) != 0u32;
                let up = select(round_bit != 0u32 && (sticky || odd), 1u32, 0u32);
                // `q` carries the implicit bit of a normal result, and a carry
                // out of the significand moves the exponent, both as wanted.
                let exponent = select(eb < 1i32, 0u32, ((eb - 1i32) as u32) << 23u32);
                product = sign | (exponent + q + up);
            }
        }
        product
    }

    /// `x * 2^64` for bits `x` below `2^-60`: exact, and normal or zero.
    #[cube]
    fn scaled_up(x: u32) -> f32 {
        let magnitude = x & 0x7fff_ffffu32;
        if magnitude >= 0x80_0000u32 {
            f32::from_bits(x + 0x2000_0000u32)
        } else {
            // A subnormal is magnitude * 2^-149; the factor is 2^-85.
            let v = magnitude as f32 * f32::from_bits(0x1500_0000u32);
            f32::from_bits(v.to_bits() | (x & 0x8000_0000u32))
        }
    }

    /// The bits of `s * 2^-64` for a multiple `s` of `2^-85`.
    #[cube]
    fn scaled_down(s: f32) -> u32 {
        let bits = s.to_bits();
        // From 2^-62 on the result is normal.
        if (bits & 0x7fff_ffffu32) >= 0x2080_0000u32 {
            bits - 0x2000_0000u32
        } else {
            // Its integer significand is s * 2^85.
            (bits & 0x8000_0000u32) | (s.abs() * f32::from_bits(0x6a00_0000u32)) as u32
        }
    }

    /// The IEEE sum of `a` and `b`, all as bits, subnormals included.
    ///
    /// One float addition is right unless the device flushes a subnormal that
    /// matters. With both operands at `2^-100` or above none occurs: the sum is
    /// a multiple of `2^-123`. With one at `2^-60` or above a flushed operand
    /// is under half an ulp of it. What is left is done scaled by `2^64`, where
    /// everything is normal, the rounding is the same and small sums are exact.
    #[cube]
    fn add_bits(a: u32, b: u32) -> u32 {
        let ma = a & 0x7fff_ffffu32;
        let mb = b & 0x7fff_ffffu32;
        if min(ma, mb) >= 0x0d80_0000u32 || max(ma, mb) >= 0x2180_0000u32 {
            (f32::from_bits(a) + f32::from_bits(b)).to_bits()
        } else {
            scaled_down(scaled_up(a) + scaled_up(b))
        }
    }

    /// `(wr * r + wg * g) + wb * b`, every operation rounded as the CPU does.
    #[cube(launch_unchecked)]
    pub fn gray_kernel(
        input: &Tensor<u32>,
        output: &mut Tensor<u32>,
        n: usize,
        wr: u32,
        wg: u32,
        wb: u32,
        #[comptime] bgr: bool,
    ) {
        let i = ABSOLUTE_POS;
        if i >= n {
            terminate!();
        }
        let (r, b) = if comptime!(bgr) {
            (input[2 * n + i], input[i])
        } else {
            (input[i], input[2 * n + i])
        };
        let g = input[n + i];
        let rg = add_bits(mul_bits(wr, r), mul_bits(wg, g));
        output[i] = add_bits(rg, mul_bits(wb, b));
    }

    /// One plane copied into three.
    #[cube(launch_unchecked)]
    pub fn gray_to_rgb_kernel(input: &Tensor<u32>, output: &mut Tensor<u32>, n: usize) {
        let i = ABSOLUTE_POS;
        if i >= n {
            terminate!();
        }
        let v = input[i];
        output[i] = v;
        output[n + i] = v;
        output[2 * n + i] = v;
    }
}

/// Threshold every value of a tensor of any shape, as `cv2.threshold` and the
/// CPU backend do, bit for bit.
///
/// A value is above the threshold when `value > thresh`, so a NaN on either
/// side is not above. What is kept, NaN payloads included, is kept unchanged.
pub fn threshold(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    thresh: f32,
    max_value: f32,
    typ: ThresholdType,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let n = check_len(input.shape(), "threshold input")?;
    let output = proto::empty(client, input.shape().clone(), f32_storage());
    if n == 0 {
        return Ok(output);
    }
    let (above, below) = match typ {
        ThresholdType::Binary => (Pick::Max, Pick::Zero),
        ThresholdType::BinaryInv => (Pick::Zero, Pick::Max),
        ThresholdType::Trunc => (Pick::Threshold, Pick::Value),
        ThresholdType::ToZero => (Pick::Value, Pick::Zero),
        ThresholdType::ToZeroInv => (Pick::Zero, Pick::Value),
    };
    let thresh_key = if thresh.is_nan() {
        // Nothing is above it.
        u32::MAX
    } else {
        order_key(thresh.to_bits())
    };
    unsafe {
        pixel::threshold_kernel::launch_unchecked(
            client,
            cubes_for(n),
            CubeDim::new_1d(CUBE_DIM),
            proto::packed(client, input).into_arg(),
            output.clone().into_arg(),
            n,
            thresh.to_bits(),
            thresh_key,
            max_value.to_bits(),
            above,
            below,
        )
    };
    Ok(output)
}

/// Colour conversion of a planar image, as the CPU backend's `cvt_color`.
///
/// * To gray: `[3, height, width]` to `[height, width]`, the weights being
///   0.299, 0.587 and 0.114. The result has the bits of the CPU's, subnormals
///   and infinities included; of a NaN only that it is one is defined.
/// * `GrayToRgb`: `[height, width]` or `[1, height, width]` to
///   `[3, height, width]`, three copies.
pub fn cvt_color(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    code: ColorConversion,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (c, h, w) = image_shape(input, "cvt_color input")?;
    let to_rgb = code == ColorConversion::GrayToRgb;
    let expected = if to_rgb { 1 } else { 3 };
    if c != expected {
        return Err(crate::Error::InvalidInput(format!(
            "{code:?} requires {expected} channel(s), got {c}"
        )));
    }
    let n = h * w;
    let out_shape = if to_rgb { vec![3, h, w] } else { vec![h, w] };
    check_len(&out_shape, "cvt_color output")?;
    let output = proto::empty(client, out_shape, f32_storage());
    if n == 0 {
        return Ok(output);
    }
    let (input, cube) = (proto::packed(client, input), CubeDim::new_1d(CUBE_DIM));
    unsafe {
        if to_rgb {
            pixel::gray_to_rgb_kernel::launch_unchecked(
                client,
                cubes_for(n),
                cube,
                input.into_arg(),
                output.clone().into_arg(),
                n,
            )
        } else {
            pixel::gray_kernel::launch_unchecked(
                client,
                cubes_for(n),
                cube,
                input.into_arg(),
                output.clone().into_arg(),
                n,
                0.299f32.to_bits(),
                0.587f32.to_bits(),
                0.114f32.to_bits(),
                code == ColorConversion::BgrToGray,
            )
        }
    };
    Ok(output)
}

// ============================================================================
// Tiles and borders
// ============================================================================

/// Output edge of one cube of the 2-D kernels: 16x16 = 256 units, the most
/// WebGPU guarantees per workgroup. One unit owns one output pixel.
const TILE: usize = 16;

/// Cubes of `TILE x TILE` units covering `planes` planes of `h x w` pixels, or
/// an error when that is more than one dispatch may hold.
fn tile_cubes(planes: usize, h: usize, w: usize, what: &str) -> crate::Result<CubeCount> {
    let counts = [w.div_ceil(TILE), h.div_ceil(TILE), planes];
    if counts
        .iter()
        .any(|&n| n > proto::MAX_CUBES_PER_DIM as usize)
    {
        return Err(crate::Error::InvalidInput(format!(
            "{what} is too long for one dispatch: {planes} planes of {h}x{w}"
        )));
    }
    let [x, y, z] = counts.map(|n| n as u32);
    Ok(CubeCount::new_3d(x, y, z))
}

fn tile_dim() -> CubeDim {
    CubeDim::new_2d(TILE as u32, TILE as u32)
}

// ============================================================================
// Resize
// ============================================================================

/// The source pixel of each output index of a `cv2.INTER_NEAREST` axis:
/// `floor(x * scale)`, with no half-pixel offset, the scale being the
/// reciprocal of `dst / src` in f64. Its rounding decides the ties, and no
/// integer formula has it: pixel 30 of 36 to 40 is source pixel 26 and not 27.
fn nearest_pixels(src: usize, dst: usize) -> impl Iterator<Item = u32> {
    let scale = 1.0 / (dst as f64 / src as f64);
    (0..dst).map(move |x| ((x as f64 * scale).floor() as usize).min(src - 1) as u32)
}

mod resample {
    use super::*;

    /// Copies the source pixels `pixels` names, for the columns and then for
    /// the rows.
    #[cube(launch_unchecked)]
    pub fn resize_nearest_kernel(
        input: &Tensor<u32>,
        pixels: &Tensor<u32>,
        output: &mut Tensor<u32>,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
    ) {
        let x = ABSOLUTE_POS_X as u32;
        let y = ABSOLUTE_POS_Y as u32;
        let z = ABSOLUTE_POS_Z as u32;
        if x >= dst_w || y >= dst_h {
            terminate!();
        }
        let column = pixels[x as usize];
        let row = pixels[(dst_w + y) as usize];
        output[((z * dst_h + y) * dst_w + x) as usize] =
            input[((z * src_h + row) * src_w + column) as usize];
    }

    /// Where output index `x` samples an axis: `(x + 0.5) * src / dst - 0.5`
    /// in `f32`, as the CPU backend computes it. On a long axis the last bit
    /// of that is a visible part of a pixel, so it has to be the same bit.
    #[cube]
    fn position(x: u32, src: u32, dst: u32) -> f32 {
        divide((x as f32 + 0.5f32) * src as f32, dst) - 0.5f32
    }

    /// `a / b` rounded to nearest, for `a` from 0.5 on and `b` below `2^24`.
    ///
    /// WebGPU lets a division be off by a few units in the last place. How far
    /// off it is follows from the remainder `a - q * b`, which is small enough
    /// to be exact in integers that wrap.
    #[cube]
    fn divide(a: f32, b: u32) -> f32 {
        let a_bits = a.to_bits();
        let b_bits = (b as f32).to_bits();
        let a_digits = (a_bits & 0x7f_ffffu32) | 0x80_0000u32;
        let b_digits = (b_bits & 0x7f_ffffu32) | 0x80_0000u32;
        // The exponent of the exact quotient below that of `a`. That of the
        // estimate can differ next to a power of two.
        let shift = (b_bits >> 23u32) - 127u32 + select(a_digits < b_digits, 1u32, 0u32);
        let exponent = ((a_bits >> 23u32) - shift) << 23u32;
        let q = (a / b as f32).to_bits();
        let q_digits = q - exponent + 0x80_0000u32;
        // In units of the last place of the quotient, times `b`.
        let remainder = (a_digits << shift) - q_digits * b;
        // The nearest whole number of units, plus 8 to keep it positive.
        let units = (2u32 * remainder + 17u32 * b) / (2u32 * b);
        f32::from_bits(q + units - 8u32)
    }

    /// Mixes `taps_x * taps_y` source pixels into each output pixel, or copies
    /// an axis that has no taps.
    #[cube(launch_unchecked)]
    pub fn resize_kernel(
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        #[comptime] taps_x: usize,
        #[comptime] taps_y: usize,
    ) {
        let x = ABSOLUTE_POS_X as u32;
        let y = ABSOLUTE_POS_Y as u32;
        let z = ABSOLUTE_POS_Z as u32;
        if x >= dst_w || y >= dst_h {
            terminate!();
        }
        let base = z * src_h * src_w;
        let mut value = 0.0f32;
        if comptime!(taps_x > 0 && taps_y > 0) {
            let across = axis_taps(position(x, src_w, dst_w), src_w, taps_x);
            let down = axis_taps(position(y, src_h, dst_h), src_h, taps_y);
            #[unroll]
            for j in 0..taps_y {
                let row = base + down.pixels[j] * src_w;
                let mut line = 0.0f32;
                #[unroll]
                for i in 0..taps_x {
                    line += input[(row + across.pixels[i]) as usize] * across.weights[i];
                }
                value += line * down.weights[j];
            }
        } else if comptime!(taps_x > 0) {
            let across = axis_taps(position(x, src_w, dst_w), src_w, taps_x);
            #[unroll]
            for i in 0..taps_x {
                let index = base + y * src_w + across.pixels[i];
                value += input[index as usize] * across.weights[i];
            }
        } else {
            let down = axis_taps(position(y, src_h, dst_h), src_h, taps_y);
            #[unroll]
            for j in 0..taps_y {
                let index = base + down.pixels[j] * src_w + x;
                value += input[index as usize] * down.weights[j];
            }
        }
        output[((z * dst_h + y) * dst_w + x) as usize] = value;
    }

    #[derive(CubeType)]
    struct AxisTaps {
        pixels: Array<u32>,
        weights: Array<f32>,
    }

    /// The pixels and weights of a sample at `position`, edge replicated.
    #[cube]
    fn axis_taps(position: f32, n: u32, #[comptime] taps: usize) -> AxisTaps {
        // Two taps of the edge pixel mix to it only up to rounding.
        let position = if comptime!(taps == 2) {
            clamp(position, 0.0f32, (n - 1u32) as f32)
        } else {
            position
        };
        let left = position.floor();
        let mut pixels = Array::<u32>::new(taps);
        #[unroll]
        for i in 0..taps {
            let pixel = left as i32 + comptime!(i as i32 + 1 - (taps / 2) as i32);
            pixels[i] = clamp(pixel, 0i32, n as i32 - 1i32) as u32;
        }
        AxisTaps {
            pixels,
            weights: tap_weights(position - left, taps),
        }
    }

    /// The weights of the taps around a sample `t` right of a pixel, which is
    /// tap `taps / 2 - 1`.
    #[cube]
    pub fn tap_weights(t: f32, #[comptime] taps: usize) -> Array<f32> {
        let mut w = Array::<f32>::new(taps);
        if comptime!(taps == 2) {
            w[0] = 1.0f32 - t;
            w[1] = t;
        } else if comptime!(taps == 4) {
            // `cv2.INTER_CUBIC`, a = -0.75, factored to be exact at t = 0.
            let s = 1.0f32 - t;
            w[0] = -0.75f32 * t * s * s;
            w[1] = 1.0f32 + t * t * (1.25f32 * t - 2.25f32);
            w[2] = 1.0f32 + s * s * (1.25f32 * s - 2.25f32);
            w[3] = -0.75f32 * s * t * t;
        } else {
            // `cv2.INTER_LANCZOS4`: sin(pi d) sin(pi d / 4) / d^2, of which
            // sin(pi d) is the same for every tap but for its sign.
            let on_left = t < 1e-6f32;
            let on_right = t > 0.999_999f32;
            let mut sum = 0.0f32;
            #[unroll]
            for i in 0..taps {
                let d = t + comptime!(3.0 - i as f32);
                let v = (d * comptime!(core::f32::consts::FRAC_PI_4)).sin() / (d * d);
                let v = v * comptime!(if i % 2 == 0 { 1.0f32 } else { -1.0f32 });
                w[i] = v;
                sum += v;
            }
            #[unroll]
            for i in 0..taps {
                let v = w[i] / sum;
                let v = select(on_left, comptime!(if i == 3 { 1.0f32 } else { 0.0f32 }), v);
                let v = select(on_right, comptime!(if i == 4 { 1.0f32 } else { 0.0f32 }), v);
                w[i] = v;
            }
        }
        w
    }
}

/// Bilinear resize to `new_shape = (width, height)`, as the CPU backend's
/// `resize`: [`resize_with`] with [`Interpolation::Linear`].
pub fn resize(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    new_shape: (usize, usize),
) -> crate::Result<TensorHandle> {
    resize_with(ctx, input, new_shape, Interpolation::Linear)
}

/// Resize to `new_shape = (width, height)` with a chosen filter, as
/// `cv2.resize` on a `CV_32F` image.
///
/// * `Nearest` takes pixel `floor(x * src / dst)`.
/// * `Linear`, `Cubic` and `Lanczos` sample at `(x + 0.5) * src / dst - 0.5`
///   with 2, 4 and 8 taps an axis and a replicated border. They are point
///   samples: a reduction aliases, as `cv2.INTER_AREA` would not.
///
/// The CPU backend has `Linear` only and runs it whatever filter is asked for;
/// the WGSL backend runs `Lanczos` for `Cubic` and declines `Nearest`.
///
/// An empty target gives an empty result, an empty source is then an error.
pub fn resize_with(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    new_shape: (usize, usize),
    interpolation: Interpolation,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (c, h, w) = image_shape(input, "resize input")?;
    let (nw, nh) = new_shape;
    let out_len = check_len(&[c, nh, nw], "resize output")?;
    let out_shape = with_size(input, nh, nw);
    if out_len == 0 {
        return Ok(proto::empty(client, out_shape, f32_storage()));
    }
    if h == 0 || w == 0 {
        return Err(crate::Error::InvalidInput(format!(
            "resize: the source is empty ({h}x{w}) and the target {nh}x{nw} is not"
        )));
    }

    if interpolation == Interpolation::Nearest {
        let pixels = nearest_pixels(w, nw).chain(nearest_pixels(h, nh)).collect();
        let output = proto::empty(client, out_shape, f32_storage());
        let cubes = tile_cubes(c, nh, nw, "resize output")?;
        unsafe {
            resample::resize_nearest_kernel::launch_unchecked(
                client,
                cubes,
                tile_dim(),
                proto::packed(client, input).into_arg(),
                upload_u32(client, pixels).into_arg(),
                output.clone().into_arg(),
                w as u32,
                h as u32,
                nw as u32,
                nh as u32,
            )
        };
        return Ok(output);
    }

    let taps = taps_of(interpolation);
    // One pass reads the square of the taps and two passes twice the taps,
    // which is less from four taps on.
    let passes: &[[usize; 2]] = if taps == 2 {
        &[[2, 2]]
    } else {
        &[[taps, 0], [0, taps]]
    };
    let mut image = proto::packed(client, input);
    let mut size = (h, w);
    for &[taps_x, taps_y] in passes {
        let (src_h, src_w) = size;
        size = (
            if taps_y > 0 { nh } else { src_h },
            if taps_x > 0 { nw } else { src_w },
        );
        let (dst_h, dst_w) = size;
        check_len(&[c, dst_h, dst_w], "resize output")?;
        let cubes = tile_cubes(c, dst_h, dst_w, "resize output")?;
        let output = proto::empty(client, with_size(input, dst_h, dst_w), f32_storage());
        unsafe {
            resample::resize_kernel::launch_unchecked(
                client,
                cubes,
                tile_dim(),
                image.into_arg(),
                output.clone().into_arg(),
                src_w as u32,
                src_h as u32,
                dst_w as u32,
                dst_h as u32,
                taps_x,
                taps_y,
            )
        };
        image = output;
    }
    Ok(image)
}

/// Taps a filter reads along each axis.
fn taps_of(interpolation: Interpolation) -> usize {
    match interpolation {
        Interpolation::Nearest => 1,
        Interpolation::Linear => 2,
        Interpolation::Cubic => 4,
        Interpolation::Lanczos => 8,
    }
}

/// The shape of `image` with another height and width.
fn with_size(image: &TensorHandle, h: usize, w: usize) -> Vec<usize> {
    let mut shape = image.shape().to_vec();
    let rank = shape.len();
    shape[rank - 2..].copy_from_slice(&[h, w]);
    shape
}

/// Upload `data` as a vector.
fn upload_u32(client: &Client, data: Vec<u32>) -> TensorHandle {
    let len = data.len();
    let handle = client.create(Bytes::from_elems(data));
    TensorHandle::new_contiguous(vec![len], handle, proto::u32_storage())
}
