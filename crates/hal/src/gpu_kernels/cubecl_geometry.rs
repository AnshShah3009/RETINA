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

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;

use crate::context::{ColorConversion, ThresholdType};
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
