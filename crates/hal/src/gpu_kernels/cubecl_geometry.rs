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

use std::hash::{DefaultHasher, Hash, Hasher};

use cubecl::bytes::Bytes;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cv_core::{CameraIntrinsics, Distortion};

use crate::context::{
    BorderMode, ColorConversion, Interpolation, MorphologyType, ThresholdType, WarpType,
};
use crate::gpu_kernels::ITEMS_PER_PASS;
use crate::gpu_kernels::cubecl_advanced::AdvancedContext;
use crate::gpu_kernels::cubecl_launch::{self as launch, Grid, Kernel};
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

/// `0..taps` in the ranges one launch may visit: a single cube cannot be split,
/// and over a million taps it would keep the GPU for more than 100 ms.
fn tap_ranges(taps: usize) -> impl Iterator<Item = (usize, usize)> {
    let step = ITEMS_PER_PASS as usize;
    (0..taps)
        .step_by(step)
        .map(move |from| (from, taps.min(from + step)))
}

/// Tells the shaders apart that `#[comptime]` arguments make of one kernel.
fn variant(args: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    args.hash(&mut hasher);
    hasher.finish()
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
        grid: Grid,
        input: &Tensor<u32>,
        output: &mut Tensor<u32>,
        n: usize,
        thresh: u32,
        thresh_key: u32,
        max_value: u32,
        #[comptime] above: Pick,
        #[comptime] below: Pick,
    ) {
        let i = grid.unit();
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
        grid: Grid,
        input: &Tensor<u32>,
        output: &mut Tensor<u32>,
        n: usize,
        wr: u32,
        wg: u32,
        wb: u32,
        #[comptime] bgr: bool,
    ) {
        let i = grid.unit();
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
    pub fn gray_to_rgb_kernel(grid: Grid, input: &Tensor<u32>, output: &mut Tensor<u32>, n: usize) {
        let i = grid.unit();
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
    let input = proto::packed(client, input);
    launch::run(
        client,
        Kernel::new("pixel::threshold_kernel").variant(variant((above, below))),
        1,
        cubes_for(n),
        |cubes, grid| unsafe {
            pixel::threshold_kernel::launch_unchecked(
                client,
                cubes,
                CubeDim::new_1d(CUBE_DIM),
                grid,
                input.clone().into_arg(),
                output.clone().into_arg(),
                n,
                thresh.to_bits(),
                thresh_key,
                max_value.to_bits(),
                above,
                below,
            )
        },
    );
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
    let input = proto::packed(client, input);
    let cube = CubeDim::new_1d(CUBE_DIM);
    if to_rgb {
        launch::run(
            client,
            Kernel::new("pixel::gray_to_rgb_kernel"),
            1,
            cubes_for(n),
            |cubes, grid| unsafe {
                pixel::gray_to_rgb_kernel::launch_unchecked(
                    client,
                    cubes,
                    cube,
                    grid,
                    input.clone().into_arg(),
                    output.clone().into_arg(),
                    n,
                )
            },
        );
    } else {
        launch::run(
            client,
            Kernel::new("pixel::gray_kernel"),
            1,
            cubes_for(n),
            |cubes, grid| unsafe {
                pixel::gray_kernel::launch_unchecked(
                    client,
                    cubes,
                    cube,
                    grid,
                    input.clone().into_arg(),
                    output.clone().into_arg(),
                    n,
                    0.299f32.to_bits(),
                    0.587f32.to_bits(),
                    0.114f32.to_bits(),
                    code == ColorConversion::BgrToGray,
                )
            },
        );
    }
    Ok(output)
}

// ============================================================================
// Tiles and borders
// ============================================================================

/// Output edge of one cube of the 2-D kernels: 16x16 = 256 units, the most
/// WebGPU guarantees per workgroup. One unit owns one output pixel.
const TILE: usize = 16;

/// Largest shared-memory allocation, in 4-byte values, a kernel asks for: the
/// 16 KiB of workgroup storage WebGPU guarantees.
const TILE_SMEM: usize = 4096;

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

/// [`BorderMode`] without its value, as a kernel constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Border {
    Constant,
    Replicate,
    Reflect,
    Reflect101,
    Wrap,
}

/// A border mode as a kernel constant and the value outside the image.
fn split_border(mode: BorderMode<f32>) -> (Border, f32) {
    match mode {
        BorderMode::Constant(value) => (Border::Constant, value),
        BorderMode::Replicate => (Border::Replicate, 0.0),
        BorderMode::Reflect => (Border::Reflect, 0.0),
        BorderMode::Reflect101 => (Border::Reflect101, 0.0),
        BorderMode::Wrap => (Border::Wrap, 0.0),
    }
}

mod border {
    use super::*;

    /// The pixel of `0..n` that stands for coordinate `p`, at any distance, or
    /// -1 for the constant outside it.
    ///
    /// `cv::borderInterpolate`; inside the image it is `p` without a division.
    #[cube]
    pub fn border_index(p: i32, n: i32, #[comptime] mode: Border) -> i32 {
        let mut index = p;
        match mode {
            Border::Constant => {
                index = select(p >= 0i32 && p < n, p, -1i32);
            }
            Border::Replicate => {
                index = clamp(p, 0i32, n - 1i32);
            }
            Border::Reflect => {
                if p < 0i32 || p >= n {
                    let c = positive_rem(p, 2i32 * n);
                    index = select(c >= n, 2i32 * n - 1i32 - c, c);
                }
            }
            Border::Reflect101 => {
                if p < 0i32 || p >= n {
                    // At least 1 for a one-pixel axis, whose only pixel is 0.
                    let period = max(2i32 * n - 2i32, 1i32);
                    let c = positive_rem(p, period);
                    index = select(c >= n, period - c, c);
                }
            }
            Border::Wrap => {
                if p < 0i32 || p >= n {
                    index = positive_rem(p, n);
                }
            }
        }
        index
    }

    /// `p.rem_euclid(n)` for a positive `n`. The remainder of a negative number
    /// is spelled out because the runtimes need not agree on its sign.
    #[cube]
    fn positive_rem(p: i32, n: i32) -> i32 {
        if p >= 0i32 {
            p % n
        } else {
            n - 1i32 - (-p - 1i32) % n
        }
    }
}

use border::border_index;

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
        grid: Grid,
        input: &Tensor<u32>,
        pixels: &Tensor<u32>,
        output: &mut Tensor<u32>,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
    ) {
        let x = grid.unit_x();
        let y = grid.unit_y();
        let z = grid.cube_z();
        if x >= dst_w || y >= dst_h {
            terminate!();
        }
        let column = pixels[x as usize];
        let row = pixels[(dst_w + y) as usize];
        output[((z * dst_h + y) * dst_w + x) as usize] =
            input[((z * src_h + row) * src_w + column) as usize];
    }

    /// A place on an axis: a pixel, and the fraction of a pixel right of it.
    #[derive(CubeType)]
    struct Position {
        left: i32,
        fraction: f32,
    }

    /// Where output index `x` samples an axis: `(x + 0.5) * src / dst - 0.5`, from
    /// a division of integers. An `f32` is off by up to 1/2000 of a pixel in column
    /// 6000. The fraction has the bits of the CPU backend's.
    #[cube]
    fn position(x: u32, src: u32, dst: u32) -> Position {
        // The `f32` position gives the pixel, at most one off. The remainder then
        // fits an `i32`, although the products wrap on long axes.
        let estimate = (x as f32 + 0.5f32) * src as f32 / dst as f32 - 0.5f32;
        let mut left = estimate.floor() as i32;
        let twice = 2i32 * dst as i32;
        let mut rest = ((2u32 * x + 1u32) * src - dst) as i32 - left * twice;
        if rest < 0i32 {
            left -= 1i32;
            rest += twice;
        } else if rest >= twice {
            left += 1i32;
            rest -= twice;
        }
        let mut fraction = 0.0f32;
        if rest > 0i32 {
            fraction = divide(rest as f32, twice as u32);
        }
        Position { left, fraction }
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
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        #[comptime] taps_x: usize,
        #[comptime] taps_y: usize,
    ) {
        let x = grid.unit_x();
        let y = grid.unit_y();
        let z = grid.cube_z();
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
    fn axis_taps(position: Position, n: u32, #[comptime] taps: usize) -> AxisTaps {
        let mut left = position.left;
        let mut fraction = position.fraction;
        // Two taps of the edge pixel mix to it only up to rounding. Left of the
        // image the second one is the neighbour, as in the CPU backend: an
        // infinite edge pixel times 0 would be NaN.
        if comptime!(taps == 2) {
            fraction = select(left < 0i32 || left >= n as i32 - 1i32, 0.0f32, fraction);
            left = select(left < 0i32, 0i32, left);
        }
        let mut pixels = Array::<u32>::new(taps);
        #[unroll]
        for i in 0..taps {
            let pixel = left + comptime!(i as i32 + 1 - (taps / 2) as i32);
            pixels[i] = clamp(pixel, 0i32, n as i32 - 1i32) as u32;
        }
        AxisTaps {
            pixels,
            weights: tap_weights(fraction, taps),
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
/// The positions are quotients of integers with the bits of the CPU backend's.
/// `cv2` rounds them to `f32`, which shows on an axis of thousands of pixels.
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
        let input = proto::packed(client, input);
        let pixels = upload_u32(client, pixels);
        launch::run(
            client,
            Kernel::new("resample::resize_nearest_kernel"),
            1,
            cubes,
            |cubes, grid| unsafe {
                resample::resize_nearest_kernel::launch_unchecked(
                    client,
                    cubes,
                    tile_dim(),
                    grid,
                    input.clone().into_arg(),
                    pixels.clone().into_arg(),
                    output.clone().into_arg(),
                    w as u32,
                    h as u32,
                    nw as u32,
                    nh as u32,
                )
            },
        );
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
        launch::run(
            client,
            Kernel::new("resample::resize_kernel").variant(variant((taps_x, taps_y))),
            1,
            cubes,
            |cubes, grid| unsafe {
                resample::resize_kernel::launch_unchecked(
                    client,
                    cubes,
                    tile_dim(),
                    grid,
                    image.clone().into_arg(),
                    output.clone().into_arg(),
                    src_w as u32,
                    src_h as u32,
                    dst_w as u32,
                    dst_h as u32,
                    taps_x,
                    taps_y,
                )
            },
        );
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

// ============================================================================
// Warp, remap and undistort
// ============================================================================

/// What a sample does at the edge of the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Edge {
    /// Taps outside the image follow the border mode.
    Blend(Border),
    /// The rule of the CPU backend's `warp`: a coordinate more than 1/64 pixel
    /// outside gives 0, any other is clamped onto the image.
    Cut,
}

/// The filter and border of the shared sampler, as a kernel constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Sampling {
    /// Taps along each axis: 1, 2, 4 or 8.
    taps: usize,
    edge: Edge,
}

impl Sampling {
    fn new(interpolation: Interpolation, edge: Edge) -> Self {
        Self {
            taps: taps_of(interpolation),
            edge,
        }
    }

    fn border(&self) -> Border {
        match self.edge {
            Edge::Blend(border) => border,
            Edge::Cut => Border::Replicate,
        }
    }
}

/// Source coordinates are clamped to this many pixels, so that converting them
/// to an integer, and adding a few pixels or a period, is defined.
const FAR: f32 = (1u32 << 29) as f32;

/// The coordinate that stands for a NaN: outside the image, the same on every
/// runtime, and the one the WGSL kernels use.
const NAN_COORDINATE: f32 = -1_048_576.0;

mod sampling {
    use super::resample::tap_weights;
    use super::*;

    /// `c` within `-FAR..=FAR`, a NaN replaced. The test is on the bits because
    /// a shader compiler may take `c != c` for false.
    #[cube]
    fn finite(c: f32) -> f32 {
        let is_nan = (c.to_bits() & 0x7fff_ffffu32) > 0x7f80_0000u32;
        clamp(select(is_nan, NAN_COORDINATE, c), -FAR, FAR)
    }

    /// The pixel nearest to `c`, clamped and not NaN, the even one at a tie.
    #[cube]
    fn nearest(c: f32) -> i32 {
        let below = c.floor();
        let half = c - below;
        let i = below as i32;
        // Not `round`, whose ties are left to the runtime.
        select(
            half > 0.5f32 || (half == 0.5f32 && i % 2i32 != 0i32),
            i + 1i32,
            i,
        )
    }

    /// One pixel of the plane that starts at `base`, or `outside` where the
    /// border mode gave an index of -1.
    #[cube]
    fn fetch(
        input: &Tensor<f32>,
        base: i32,
        width: i32,
        x: i32,
        y: i32,
        outside: f32,
        #[comptime] border: Border,
    ) -> f32 {
        if comptime!(border == Border::Constant) {
            let mut v = outside;
            if x >= 0i32 && y >= 0i32 {
                v = input[(base + y * width + x) as usize];
            }
            v
        } else {
            input[(base + y * width + x) as usize]
        }
    }

    /// The image at `(x, y)`, in pixels of the plane that starts at `base`.
    #[cube]
    pub fn sample(
        input: &Tensor<f32>,
        base: i32,
        width: i32,
        height: i32,
        x: f32,
        y: f32,
        outside: f32,
        #[comptime] how: Sampling,
    ) -> f32 {
        let border = comptime!(how.border());
        let mut x = finite(x);
        let mut y = finite(y);
        let mut covered = true;
        if comptime!(how.edge == Edge::Cut) {
            let eps = 0.015_625f32;
            let max_x = (width - 1i32) as f32;
            let max_y = (height - 1i32) as f32;
            covered = x >= -eps && x <= max_x + eps && y >= -eps && y <= max_y + eps;
            x = clamp(x, 0.0f32, max_x);
            y = clamp(y, 0.0f32, max_y);
        }
        let mut sum = 0.0f32;
        if covered {
            if comptime!(how.taps == 1) {
                let column = border_index(nearest(x), width, border);
                let row = border_index(nearest(y), height, border);
                sum = fetch(input, base, width, column, row, outside, border);
            } else {
                let taps = comptime!(how.taps);
                let left = x.floor();
                let top = y.floor();
                let wx = tap_weights(x - left, taps);
                let wy = tap_weights(y - top, taps);
                let mut columns = Array::<i32>::new(taps);
                #[unroll]
                for i in 0..taps {
                    let column = left as i32 + comptime!(i as i32 + 1 - (taps / 2) as i32);
                    columns[i] = border_index(column, width, border);
                }
                #[unroll]
                for j in 0..taps {
                    let row = top as i32 + comptime!(j as i32 + 1 - (taps / 2) as i32);
                    let row = border_index(row, height, border);
                    let mut line = 0.0f32;
                    #[unroll]
                    for i in 0..taps {
                        let v = fetch(input, base, width, columns[i], row, outside, border);
                        line += v * wx[i];
                    }
                    sum += line * wy[j];
                }
            }
        }
        sum
    }

    /// Samples every plane at the coordinates two maps give.
    #[cube(launch_unchecked)]
    pub fn remap_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        map_x: &Tensor<f32>,
        map_y: &Tensor<f32>,
        output: &mut Tensor<f32>,
        src_w: i32,
        src_h: i32,
        dst_w: i32,
        dst_h: i32,
        outside: f32,
        #[comptime] how: Sampling,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        let z = grid.cube_z() as i32;
        if x >= dst_w || y >= dst_h {
            terminate!();
        }
        let i = y * dst_w + x;
        let (sx, sy) = (map_x[i as usize], map_y[i as usize]);
        let base = z * src_w * src_h;
        let v = sample(input, base, src_w, src_h, sx, sy, outside, how);
        output[(z * dst_w * dst_h + i) as usize] = v;
    }

    /// Samples every plane at the coordinates of a projection.
    ///
    /// `projection` holds a row-major 3x3 matrix from output pixels to source
    /// pixels. With `camera` the matrix gives normalised image coordinates,
    /// and `fx fy cx cy k1 k2 k3 p1 p2` after it distort and project those.
    #[cube(launch_unchecked)]
    pub fn project_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        projection: &Sequence<f32>,
        output: &mut Tensor<f32>,
        src_w: i32,
        src_h: i32,
        dst_w: i32,
        dst_h: i32,
        outside: f32,
        #[comptime] camera: bool,
        #[comptime] how: Sampling,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        let z = grid.cube_z() as i32;
        if x >= dst_w || y >= dst_h {
            terminate!();
        }
        let m = projection;
        let (fx, fy) = (x as f32, y as f32);
        let depth = m[6] * fx + m[7] * fy + m[8];
        let mut sx = (m[0] * fx + m[1] * fy + m[2]) / depth;
        let mut sy = (m[3] * fx + m[4] * fy + m[5]) / depth;
        if comptime!(camera) {
            let (k1, k2, k3) = (m[13], m[14], m[15]);
            let (p1, p2) = (m[16], m[17]);
            let (xx, yy, xy) = (sx * sx, sy * sy, sx * sy);
            let r2 = xx + yy;
            let radial = 1.0f32 + r2 * (k1 + r2 * (k2 + r2 * k3));
            let u = sx * radial + 2.0f32 * p1 * xy + p2 * (r2 + 2.0f32 * xx);
            let v = sy * radial + p1 * (r2 + 2.0f32 * yy) + 2.0f32 * p2 * xy;
            sx = u * m[9] + m[11];
            sy = v * m[10] + m[12];
        }
        let base = z * src_w * src_h;
        let v = sample(input, base, src_w, src_h, sx, sy, outside, how);
        output[((z * dst_h + y) * dst_w + x) as usize] = v;
    }
}

/// Launches [`sampling::project_kernel`] into a new `(width, height)` image.
fn project(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    (nw, nh): (usize, usize),
    projection: &[f32],
    outside: f32,
    how: Sampling,
    what: &str,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (c, h, w) = image_shape(input, what)?;
    let cubes = tile_cubes(c, nh, nw, what)?;
    let output = proto::empty(client, with_size(input, nh, nw), f32_storage());
    let input = proto::packed(client, input);
    launch::run(
        client,
        Kernel::new("sampling::project_kernel").variant(variant((projection.len() > 9, how))),
        1,
        cubes,
        |cubes, grid| unsafe {
            sampling::project_kernel::launch_unchecked(
                client,
                cubes,
                tile_dim(),
                grid,
                input.clone().into_arg(),
                projection.iter().copied().collect(),
                output.clone().into_arg(),
                w as i32,
                h as i32,
                nw as i32,
                nh as i32,
                outside,
                projection.len() > 9,
                how,
            )
        },
    );
    Ok(output)
}

/// Bilinear affine or perspective warp to `new_shape = (width, height)`, as
/// the CPU backend's `warp`.
///
/// `matrix` maps output pixels to source pixels, the direction of
/// `cv2.WARP_INVERSE_MAP`. An output whose source lies outside the image is 0,
/// where `cv2` with a constant border blends across the edge; [`warp_with`]
/// does that. As on the CPU backend the coordinates are divided by the last
/// row of the matrix for either type, so the type changes nothing.
pub fn warp(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    matrix: &[[f32; 3]; 3],
    new_shape: (usize, usize),
    _typ: WarpType,
) -> crate::Result<TensorHandle> {
    warp_sampled(ctx, input, matrix, new_shape, Interpolation::Linear, None)
}

/// Affine or perspective warp to `new_shape = (width, height)` with a chosen
/// filter and border, as `cv2.warpAffine` and `cv2.warpPerspective` with
/// `cv2.WARP_INVERSE_MAP`.
///
/// The coordinates are divided by the last row of the matrix, which is `0 0 1`
/// for an affine warp. `cv2` rounds them to 1/32 pixel for `Lanczos`, and this
/// does not. A nearest sample halfway between two pixels takes the even one,
/// as in `cv2` 5; before, an affine warp took the upper one.
pub fn warp_with(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    matrix: &[[f32; 3]; 3],
    new_shape: (usize, usize),
    interpolation: Interpolation,
    border_mode: BorderMode<f32>,
) -> crate::Result<TensorHandle> {
    let border = Some(border_mode);
    warp_sampled(ctx, input, matrix, new_shape, interpolation, border)
}

/// [`warp_with`], or [`warp`] without a border mode.
fn warp_sampled(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    matrix: &[[f32; 3]; 3],
    (nw, nh): (usize, usize),
    interpolation: Interpolation,
    border_mode: Option<BorderMode<f32>>,
) -> crate::Result<TensorHandle> {
    let (c, h, w) = image_shape(input, "warp input")?;
    let out_len = check_len(&[c, nh, nw], "warp output")?;
    if c * h * w == 0 {
        return Err(crate::Error::InvalidInput(format!(
            "warp: the source image {:?} is empty",
            input.shape()
        )));
    }
    if out_len == 0 {
        let shape = with_size(input, nh, nw);
        return Ok(proto::empty(ctx.client(), shape, f32_storage()));
    }
    let (edge, outside) = match border_mode.map(split_border) {
        Some((border, value)) => (Edge::Blend(border), value),
        None => (Edge::Cut, 0.0),
    };
    let how = Sampling::new(interpolation, edge);
    project(
        ctx,
        input,
        (nw, nh),
        matrix.as_flattened(),
        outside,
        how,
        "warp",
    )
}

/// Samples every plane of `input` at `(map_x, map_y)`, as `cv2.remap` with
/// `CV_32FC1` maps, of which the output takes its size.
///
/// * `map_x`, `map_y`: `[height, width]`, source pixels. A NaN lies outside
///   the image, like any coordinate far from it. `cv2` rounds the coordinates
///   to 1/32 pixel for `Lanczos`, and this does not.
///
/// An empty map gives an empty result, an empty image is then an error.
pub fn remap(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    map_x: &TensorHandle,
    map_y: &TensorHandle,
    interpolation: Interpolation,
    border_mode: BorderMode<f32>,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (c, h, w) = image_shape(input, "remap input")?;
    let (nh, nw) = match (&map_x.shape()[..], &map_y.shape()[..]) {
        (&[nh, nw], other) if other == [nh, nw] => (nh, nw),
        (x, y) => {
            return Err(crate::Error::InvalidInput(format!(
                "remap: the maps must be [height, width] and alike, got {x:?} and {y:?}"
            )));
        }
    };
    let out_len = check_len(&[c, nh, nw], "remap output")?;
    let output = proto::empty(client, with_size(input, nh, nw), f32_storage());
    if out_len == 0 {
        return Ok(output);
    }
    if h * w == 0 {
        return Err(crate::Error::InvalidInput(
            "remap: cannot sample an empty image".into(),
        ));
    }
    let (border, outside) = split_border(border_mode);
    let how = Sampling::new(interpolation, Edge::Blend(border));
    let cubes = tile_cubes(c, nh, nw, "remap output")?;
    let input = proto::packed(client, input);
    let map_x = proto::packed(client, map_x);
    let map_y = proto::packed(client, map_y);
    launch::run(
        client,
        Kernel::new("sampling::remap_kernel").variant(variant(how)),
        1,
        cubes,
        |cubes, grid| unsafe {
            sampling::remap_kernel::launch_unchecked(
                client,
                cubes,
                tile_dim(),
                grid,
                input.clone().into_arg(),
                map_x.clone().into_arg(),
                map_y.clone().into_arg(),
                output.clone().into_arg(),
                w as i32,
                h as i32,
                nw as i32,
                nh as i32,
                outside,
                how,
            )
        },
    );
    Ok(output)
}

/// Undistorts and rectifies every plane of `input`, as `cv2.remap` with the
/// maps of `cv2.initUndistortRectifyMap`, without building them.
///
/// The output has the size of `new_intrinsics`, which with `rectification`
/// must be invertible. The coordinates are computed in `f32`, which puts them
/// within about 1e-4 pixel of OpenCV's at 1080p.
#[allow(clippy::too_many_arguments)]
pub fn undistort(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    intrinsics: &CameraIntrinsics,
    distortion: &Distortion,
    rectification: &nalgebra::Matrix3<f64>,
    new_intrinsics: &CameraIntrinsics,
    interpolation: Interpolation,
    border_mode: BorderMode<f32>,
) -> crate::Result<TensorHandle> {
    let (c, h, w) = image_shape(input, "undistort input")?;
    let (nw, nh) = (
        new_intrinsics.width as usize,
        new_intrinsics.height as usize,
    );
    if check_len(&[c, nh, nw], "undistort output")? == 0 {
        let shape = with_size(input, nh, nw);
        return Ok(proto::empty(ctx.client(), shape, f32_storage()));
    }
    if h * w == 0 {
        return Err(crate::Error::InvalidInput(
            "undistort: cannot sample an empty image".into(),
        ));
    }
    let singular = |what: &str| {
        crate::Error::InvalidInput(format!(
            "undistort: {what} has no inverse, so no map exists"
        ))
    };
    let from_new = new_intrinsics
        .try_inverse_matrix()
        .ok_or_else(|| singular("new_intrinsics"))?;
    let unrotate = rectification
        .try_inverse()
        .ok_or_else(|| singular("rectification"))?;
    // nalgebra iterates by column.
    let normalise = (unrotate * from_new).transpose();
    let (k, d) = (intrinsics, distortion);
    let camera = [k.fx, k.fy, k.cx, k.cy, d.k1, d.k2, d.k3, d.p1, d.p2];
    let projection: Vec<f32> = normalise.iter().chain(&camera).map(|&v| v as f32).collect();

    let (border, outside) = split_border(border_mode);
    let how = Sampling::new(interpolation, Edge::Blend(border));
    project(ctx, input, (nw, nh), &projection, outside, how, "undistort")
}

// ============================================================================
// Morphology
// ============================================================================

/// Largest rectangle side [`morph::rect_tile_kernel`] takes. It filters
/// `kh - 1` extra rows per tile, so passes over whole lines overtake it.
const RECT_MAX_TILED: usize = 15;

/// Pixels a morphological line pass reads per output, unless the line is
/// longer than its square.
const LINE_TAPS: usize = 16;

/// How far a structuring element reaches from its anchor.
#[derive(Clone, Copy, Debug)]
struct Reach {
    left: usize,
    right: usize,
    up: usize,
    down: usize,
}

/// Images are compared as integers that order like the values: a load or a
/// store of a key never flushes a subnormal, and a NaN has a defined place.
mod morph {
    use super::*;

    /// Bits of a value to its key, in the order -infinity to infinity with -0
    /// below 0. A NaN is the key that loses to every other.
    #[cube]
    fn encode(bits: u32, #[comptime] dilate: bool) -> u32 {
        let key = select(bits >= 0x8000_0000u32, !bits, bits | 0x8000_0000u32);
        let is_nan = (bits & 0x7fff_ffffu32) > 0x7f80_0000u32;
        select(is_nan, identity(dilate), key)
    }

    /// The bits a key stands for.
    #[cube]
    fn decode(key: u32) -> u32 {
        select(key >= 0x8000_0000u32, key & 0x7fff_ffffu32, !key)
    }

    /// The key that loses to every other. It decodes to a NaN.
    #[cube]
    fn identity(#[comptime] dilate: bool) -> u32 {
        if comptime!(dilate) {
            0u32
        } else {
            0xffff_ffffu32
        }
    }

    #[cube]
    fn better(a: u32, b: u32, #[comptime] dilate: bool) -> u32 {
        if comptime!(dilate) {
            max(a, b)
        } else {
            min(a, b)
        }
    }

    /// A `kw x kh` rectangle around the anchor `(left, up)`, replicate border,
    /// one 16x16 tile per cube.
    ///
    /// The cube reduces the `16 + kh - 1` rows its tile depends on
    /// horizontally into shared memory, then reduces that vertically.
    #[cube(launch_unchecked)]
    pub fn rect_tile_kernel(
        grid: Grid,
        input: &Tensor<u32>,
        output: &mut Tensor<u32>,
        width: i32,
        height: i32,
        left: i32,
        up: i32,
        #[comptime] kw: usize,
        #[comptime] kh: usize,
        #[comptime] dilate: bool,
    ) {
        let cells = comptime!((TILE + kh - 1) * TILE);
        let mut rows = Shared::<[u32]>::new_slice(cells);
        let plane = grid.cube_z() as i32 * width * height;
        let ox = grid.cube_x() as i32 * comptime!(TILE as i32) - left;
        let oy = grid.cube_y() as i32 * comptime!(TILE as i32) - up;
        let mut i = UNIT_POS as usize;
        while i < cells {
            let row = clamp(oy + (i / TILE) as i32, 0i32, height - 1i32);
            let row = plane + row * width;
            let first = ox + (i % TILE) as i32;
            let mut key = identity(dilate);
            #[unroll]
            for t in 0..kw {
                let column = clamp(first + comptime!(t as i32), 0i32, width - 1i32);
                key = better(key, encode(input[(row + column) as usize], dilate), dilate);
            }
            rows[i] = key;
            i += comptime!(TILE * TILE);
        }
        sync_cube();

        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x < width && y < height {
            let base = UNIT_POS_Y as usize * TILE + UNIT_POS_X as usize;
            let mut key = identity(dilate);
            #[unroll]
            for t in 0..kh {
                key = better(key, rows[base + comptime!(t * TILE)], dilate);
            }
            output[(plane + y * width + x) as usize] = decode(key);
        }
    }

    /// The best of `taps` pixels of a line, `step` apart from `first` on but
    /// none beyond `last`, all relative to the output pixel; replicate border.
    #[cube(launch_unchecked)]
    pub fn line_kernel(
        grid: Grid,
        input: &Tensor<u32>,
        output: &mut Tensor<u32>,
        width: i32,
        height: i32,
        first: i32,
        step: i32,
        last: i32,
        taps: i32,
        #[comptime] vertical: bool,
        #[comptime] dilate: bool,
        #[comptime] reads_keys: bool,
        #[comptime] writes_keys: bool,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x >= width || y >= height {
            terminate!();
        }
        let plane = grid.cube_z() as i32 * width * height;
        let mut key = identity(dilate);
        for t in 0..taps {
            let offset = min(first + t * step, last);
            let index = if comptime!(vertical) {
                clamp(y + offset, 0i32, height - 1i32) * width + x
            } else {
                y * width + clamp(x + offset, 0i32, width - 1i32)
            };
            let v = input[(plane + index) as usize];
            if comptime!(reads_keys) {
                key = better(key, v, dilate);
            } else {
                key = better(key, encode(v, dilate), dilate);
            }
        }
        let index = (plane + y * width + x) as usize;
        if comptime!(writes_keys) {
            output[index] = key;
        } else {
            output[index] = decode(key);
        }
    }

    /// Any element within `edge_x - 16` columns and `edge_y - 16` rows,
    /// replicate border, one 16x16 tile per cube.
    ///
    /// The cube copies its tile and the pixels around it that the element
    /// reaches into shared memory. `offsets` are places in that copy relative
    /// to the first pixel the output's element could touch.
    #[cube(launch_unchecked)]
    pub fn element_tile_kernel(
        grid: Grid,
        input: &Tensor<u32>,
        offsets: &Tensor<u32>,
        output: &mut Tensor<u32>,
        width: i32,
        height: i32,
        left: i32,
        up: i32,
        taps: u32,
        #[comptime] edge_x: usize,
        #[comptime] edge_y: usize,
        #[comptime] dilate: bool,
    ) {
        let cells = comptime!(edge_x * edge_y);
        let mut tile = Shared::<[u32]>::new_slice(cells);
        let plane = grid.cube_z() as i32 * width * height;
        let ox = grid.cube_x() as i32 * comptime!(TILE as i32) - left;
        let oy = grid.cube_y() as i32 * comptime!(TILE as i32) - up;
        let mut i = UNIT_POS as usize;
        while i < cells {
            let row = clamp(oy + (i / edge_x) as i32, 0i32, height - 1i32);
            let column = clamp(ox + (i % edge_x) as i32, 0i32, width - 1i32);
            tile[i] = encode(input[(plane + row * width + column) as usize], dilate);
            i += comptime!(TILE * TILE);
        }
        sync_cube();

        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x < width && y < height {
            let base = UNIT_POS_Y * comptime!(edge_x as u32) + UNIT_POS_X;
            let mut key = identity(dilate);
            for t in 0..taps {
                key = better(key, tile[(base + offsets[t as usize]) as usize], dilate);
            }
            output[(plane + y * width + x) as usize] = decode(key);
        }
    }

    /// Any element, reading every tap from the image. `offsets` holds the
    /// column and then the row of each tap relative to the output pixel.
    ///
    /// One launch visits the taps `from..to`, so that no cube runs for long;
    /// the output holds the best of the ones before.
    #[cube(launch_unchecked)]
    pub fn element_direct_kernel(
        grid: Grid,
        input: &Tensor<u32>,
        offsets: &Tensor<i32>,
        output: &mut Tensor<u32>,
        width: i32,
        height: i32,
        from: u32,
        to: u32,
        #[comptime] dilate: bool,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x >= width || y >= height {
            terminate!();
        }
        let plane = grid.cube_z() as i32 * width * height;
        let index = (plane + y * width + x) as usize;
        let mut key = identity(dilate);
        if from > 0 {
            key = encode(output[index], dilate);
        }
        for t in from..to {
            let column = clamp(x + offsets[(2u32 * t) as usize], 0i32, width - 1i32);
            let row = clamp(y + offsets[(2u32 * t + 1u32) as usize], 0i32, height - 1i32);
            let v = input[(plane + row * width + column) as usize];
            key = better(key, encode(v, dilate), dilate);
        }
        output[index] = decode(key);
    }

    #[cube(launch_unchecked)]
    pub fn fill_kernel(grid: Grid, output: &mut Tensor<f32>, n: usize, value: f32) {
        if grid.unit() < n {
            output[grid.unit()] = value;
        }
    }
}

/// Erosion, dilation, opening or closing by a structuring element, as the CPU
/// backend's `morphology` and `cv2.morphologyEx` with `BORDER_REPLICATE`.
///
/// * `kernel`: the element, row by row; every byte but 0 is a tap
/// * `kernel_shape`: its `(height, width)`. The anchor is
///   `(width / 2, height / 2)`. An empty element is a 3x3 square, as in OpenCV
/// * `iterations`: of the erosion and of the dilation; with 0 the result is a
///   copy of the input
///
/// The images are `f32`, and give what the CPU backend gives for the same
/// values as `u8`. An element without taps gives its identities, 0 for a
/// dilation and 255 for an erosion. A NaN is ignored, and is the result only
/// where every tap reads one.
///
/// A rectangle around its anchor is separable, and iterating one gives a
/// larger one: it costs a few passes whatever its size and `iterations`. Any
/// other element costs its number of taps, `iterations` times.
pub fn morphology(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    typ: MorphologyType,
    kernel: &[u8],
    kernel_shape: (usize, usize),
    iterations: u32,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (c, h, w) = image_shape(input, "morphology input")?;
    let (kh, kw) = kernel_shape;
    if kh.checked_mul(kw) != Some(kernel.len()) {
        return Err(crate::Error::InvalidInput(format!(
            "morphology: a {kh}x{kw} element does not have {} values",
            kernel.len()
        )));
    }
    if c * h * w == 0 {
        return Ok(proto::empty(client, input.shape().clone(), f32_storage()));
    }
    if iterations == 0 {
        // A new buffer, so that writing to one does not change the other.
        return Ok(cubecl::std::tensor::into_contiguous(
            client,
            input.clone().binding(),
            input.dtype,
        ));
    }
    if kernel.is_empty() {
        return morphology(ctx, input, typ, &[1; 9], (3, 3), iterations);
    }

    let taps: Vec<(i32, i32)> = (0..kernel.len())
        .filter(|&i| kernel[i] != 0)
        .map(|i| {
            let (x, y) = (i % kw, i / kw);
            (x as i32 - (kw / 2) as i32, y as i32 - (kh / 2) as i32)
        })
        .collect();
    let steps: &[bool] = match typ {
        MorphologyType::Erode => &[false],
        MorphologyType::Dilate => &[true],
        MorphologyType::Open => &[false, true],
        MorphologyType::Close => &[true, false],
    };
    let mut image = proto::packed(client, input);
    for &dilate in steps {
        image = if taps.is_empty() {
            let identity = if dilate { 0.0 } else { 255.0 };
            let output = proto::empty(client, input.shape().clone(), f32_storage());
            let (n, cube) = (c * h * w, CubeDim::new_1d(CUBE_DIM));
            launch::run(
                client,
                Kernel::new("morph::fill_kernel"),
                1,
                cubes_for(n),
                |cubes, grid| unsafe {
                    morph::fill_kernel::launch_unchecked(
                        client,
                        cubes,
                        cube,
                        grid,
                        output.clone().into_arg(),
                        n,
                        identity,
                    )
                },
            );
            output
        } else if let Some(reach) = centred_rectangle(&taps) {
            // Growing a rectangle n times is growing it once by n times its
            // reach, and past the far edge there is nothing new to read.
            let n = iterations as usize;
            let reach = Reach {
                left: reach.left.saturating_mul(n).min(w - 1),
                right: reach.right.saturating_mul(n).min(w - 1),
                up: reach.up.saturating_mul(n).min(h - 1),
                down: reach.down.saturating_mul(n).min(h - 1),
            };
            morph_rectangle(client, &image, reach, dilate)?
        } else {
            for _ in 0..iterations {
                image = morph_element(client, &image, &taps, dilate)?;
            }
            image
        };
    }
    Ok(image)
}

/// The reach of `taps` if they fill a rectangle that includes the anchor.
fn centred_rectangle(taps: &[(i32, i32)]) -> Option<Reach> {
    let (x0, x1, y0, y1) = crate::cpu::morph_rect::as_rectangle(taps)?;
    (x0 <= 0 && x1 >= 0 && y0 <= 0 && y1 >= 0).then_some(Reach {
        left: x0.unsigned_abs() as usize,
        right: x1 as usize,
        up: y0.unsigned_abs() as usize,
        down: y1 as usize,
    })
}

fn morph_rectangle(
    client: &Client,
    input: &TensorHandle,
    reach: Reach,
    dilate: bool,
) -> crate::Result<TensorHandle> {
    let (c, h, w) = image_shape(input, "morphology input")?;
    let cubes = tile_cubes(c, h, w, "morphology input")?;
    let new_image = || proto::empty(client, input.shape().clone(), f32_storage());
    let (kw, kh) = (reach.left + reach.right + 1, reach.up + reach.down + 1);
    if kw.max(kh) <= RECT_MAX_TILED {
        let output = new_image();
        launch::run(
            client,
            Kernel::new("morph::rect_tile_kernel").variant(variant((kw, kh, dilate))),
            1,
            cubes,
            |cubes, grid| unsafe {
                morph::rect_tile_kernel::launch_unchecked(
                    client,
                    cubes,
                    tile_dim(),
                    grid,
                    input.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    reach.left as i32,
                    reach.up as i32,
                    kw,
                    kh,
                    dilate,
                )
            },
        );
        return Ok(output);
    }

    let mut passes = line_passes(reach.left, reach.right, false);
    passes.extend(line_passes(reach.up, reach.down, true));
    let mut image = input.clone();
    for (i, pass) in passes.iter().enumerate() {
        let output = new_image();
        launch::run(
            client,
            Kernel::new("morph::line_kernel").variant(variant((
                pass.vertical,
                dilate,
                i > 0,
                i + 1 < passes.len(),
            ))),
            pass.taps as usize,
            cubes.clone(),
            |cubes, grid| unsafe {
                morph::line_kernel::launch_unchecked(
                    client,
                    cubes,
                    tile_dim(),
                    grid,
                    image.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    pass.first,
                    pass.step,
                    pass.last,
                    pass.taps,
                    pass.vertical,
                    dilate,
                    i > 0,
                    i + 1 < passes.len(),
                )
            },
        );
        image = output;
    }
    Ok(image)
}

/// The arguments of one [`morph::line_kernel`].
#[derive(Debug)]
struct LinePass {
    first: i32,
    step: i32,
    last: i32,
    taps: i32,
    vertical: bool,
}

/// Passes that reduce the pixels from `before` before an output to `after`
/// after it: none for the pixel alone, one up to [`LINE_TAPS`], otherwise two.
///
/// The second reads every `run`-th result of a first that reduced runs of
/// `run` pixels. Clamping its taps to the image adds no pixel the whole line
/// would not have, because `before` and `after` are at least the first pass's.
fn line_passes(before: usize, after: usize, vertical: bool) -> Vec<LinePass> {
    let length = before + after + 1;
    if length == 1 {
        return Vec::new();
    }
    let pass = |before: usize, after: usize, step: usize| LinePass {
        first: -(before as i32),
        step: step as i32,
        last: after as i32,
        taps: (before + after).div_ceil(step) as i32 + 1,
        vertical,
    };
    if length <= LINE_TAPS {
        return vec![pass(before, after, 1)];
    }
    let run = length.isqrt().max(LINE_TAPS / 2);
    let run_before = (run / 2).min(before).max((run - 1).saturating_sub(after));
    let run_after = run - 1 - run_before;
    vec![
        pass(run_before, run_after, 1),
        pass(before - run_before, after - run_after, run),
    ]
}

fn morph_element(
    client: &Client,
    input: &TensorHandle,
    taps: &[(i32, i32)],
    dilate: bool,
) -> crate::Result<TensorHandle> {
    let (c, h, w) = image_shape(input, "morphology input")?;
    let cubes = tile_cubes(c, h, w, "morphology input")?;
    let output = proto::empty(client, input.shape().clone(), f32_storage());
    let range = |axis: fn(&(i32, i32)) -> i32| {
        let of = || taps.iter().map(axis);
        (of().min().unwrap_or(0), of().max().unwrap_or(0))
    };
    let ((x0, x1), (y0, y1)) = (range(|t| t.0), range(|t| t.1));
    let edge = |lo: i32, hi: i32| TILE + (hi - lo) as usize;
    let (edge_x, edge_y) = (edge(x0, x1), edge(y0, y1));
    if edge_x.saturating_mul(edge_y) <= TILE_SMEM {
        let offsets: Vec<u32> = taps
            .iter()
            .map(|&(x, y)| (y - y0) as u32 * edge_x as u32 + (x - x0) as u32)
            .collect();
        let offsets = upload_u32(client, offsets);
        launch::run(
            client,
            Kernel::new("morph::element_tile_kernel").variant(variant((edge_x, edge_y, dilate))),
            taps.len(),
            cubes,
            |cubes, grid| unsafe {
                morph::element_tile_kernel::launch_unchecked(
                    client,
                    cubes,
                    tile_dim(),
                    grid,
                    input.clone().into_arg(),
                    offsets.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    -x0,
                    -y0,
                    taps.len() as u32,
                    edge_x,
                    edge_y,
                    dilate,
                )
            },
        );
    } else {
        let offsets: Vec<u32> = taps
            .iter()
            .flat_map(|&(x, y)| [x as u32, y as u32])
            .collect();
        let offsets = upload_u32(client, offsets);
        let kernel = Kernel::new("morph::element_direct_kernel").variant(variant(dilate));
        for (from, to) in tap_ranges(taps.len()) {
            launch::run(
                client,
                kernel,
                to - from,
                cubes.clone(),
                |cubes, grid| unsafe {
                    morph::element_direct_kernel::launch_unchecked(
                        client,
                        cubes,
                        tile_dim(),
                        grid,
                        input.clone().into_arg(),
                        offsets.clone().into_arg(),
                        output.clone().into_arg(),
                        w as i32,
                        h as i32,
                        from as u32,
                        to as u32,
                        dilate,
                    )
                },
            );
        }
    }
    Ok(output)
}

// ============================================================================
// Pyramid
// ============================================================================

mod pyramid {
    use super::*;

    /// `[1 4 6 4 1]`.
    fn weight(tap: usize) -> f32 {
        [1.0, 4.0, 6.0, 4.0, 1.0][tap]
    }

    /// Rows of the source a tile of the output depends on.
    const ROWS: usize = 2 * TILE + 3;

    /// `[1 4 6 4 1] / 16` along each axis at every second pixel, reflect-101
    /// border, one 16x16 tile of the output per cube.
    ///
    /// The cube filters the 35 rows its tile depends on horizontally into
    /// shared memory, then filters that vertically: 11 reads per output pixel
    /// where the 5x5 window takes 25.
    #[cube(launch_unchecked)]
    pub fn pyramid_down_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        output: &mut Tensor<f32>,
        src_w: i32,
        src_h: i32,
        dst_w: i32,
        dst_h: i32,
    ) {
        let cells = comptime!(ROWS * TILE);
        let mut rows = Shared::<[f32]>::new_slice(cells);
        let z = grid.cube_z() as i32;
        let ox = grid.cube_x() as i32 * comptime!(TILE as i32);
        let oy = grid.cube_y() as i32 * comptime!(TILE as i32);
        let mut i = UNIT_POS as usize;
        while i < cells {
            let row = 2i32 * oy + (i / TILE) as i32 - 2i32;
            let row = z * src_h + border_index(row, src_h, Border::Reflect101);
            let left = 2i32 * (ox + (i % TILE) as i32) - 2i32;
            let mut sum = 0.0f32;
            #[unroll]
            for t in 0..5usize {
                let column = left + comptime!(t as i32);
                let column = border_index(column, src_w, Border::Reflect101);
                sum += input[(row * src_w + column) as usize] * comptime!(weight(t));
            }
            rows[i] = sum;
            i += comptime!(TILE * TILE);
        }
        sync_cube();

        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x < dst_w && y < dst_h {
            let base = 2usize * UNIT_POS_Y as usize * TILE + UNIT_POS_X as usize;
            let mut sum = 0.0f32;
            #[unroll]
            for t in 0..5usize {
                sum += rows[base + comptime!(t * TILE)] * comptime!(weight(t));
            }
            output[((z * dst_h + y) * dst_w + x) as usize] = sum / 256.0f32;
        }
    }
}

/// One level of a Gaussian pyramid, as the CPU backend's `pyramid_down` and
/// `cv2.pyrDown`: half the size, rounded up, filtered with
/// `[1 4 6 4 1] / 16` along each axis and a reflect-101 border.
///
/// An image without pixels is an error, one without channels gives none.
pub fn pyramid_down(ctx: &AdvancedContext, input: &TensorHandle) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (c, h, w) = image_shape(input, "pyramid_down input")?;
    if h == 0 || w == 0 {
        return Err(crate::Error::InvalidInput(format!(
            "pyramid_down requires a non-empty image, got {h}x{w}"
        )));
    }
    let (nh, nw) = (h.div_ceil(2), w.div_ceil(2));
    let output = proto::empty(client, with_size(input, nh, nw), f32_storage());
    if c == 0 {
        return Ok(output);
    }
    let cubes = tile_cubes(c, nh, nw, "pyramid_down output")?;
    let input = proto::packed(client, input);
    launch::run(
        client,
        Kernel::new("pyramid::pyramid_down_kernel"),
        1,
        cubes,
        |cubes, grid| unsafe {
            pyramid::pyramid_down_kernel::launch_unchecked(
                client,
                cubes,
                tile_dim(),
                grid,
                input.clone().into_arg(),
                output.clone().into_arg(),
                w as i32,
                h as i32,
                nw as i32,
                nh as i32,
            )
        },
    );
    Ok(output)
}

// ============================================================================
// Convolution
// ============================================================================

/// Largest filter whose taps are unrolled.
const FILTER_MAX_UNROLLED_TAPS: usize = 64;

mod filter {
    use super::*;

    /// One pixel of the plane that starts at `base`, borders resolved.
    #[cube]
    fn pixel(
        input: &Tensor<f32>,
        base: i32,
        width: i32,
        height: i32,
        x: i32,
        y: i32,
        outside: f32,
        #[comptime] border: Border,
    ) -> f32 {
        let column = border_index(x, width, border);
        let row = border_index(y, height, border);
        let mut v = outside;
        // Only a constant border has an outside.
        if comptime!(border != Border::Constant) || (column >= 0i32 && row >= 0i32) {
            v = input[(base + row * width + column) as usize];
        }
        v
    }

    /// A `kw x kh` filter, one 16x16 tile per cube.
    ///
    /// The cube copies its tile and the pixels around it that the filter
    /// reaches into shared memory, which resolves the border once per pixel
    /// and not once per tap.
    #[cube(launch_unchecked)]
    pub fn filter_tile_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        weights: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        outside: f32,
        #[comptime] kw: usize,
        #[comptime] kh: usize,
        #[comptime] border: Border,
    ) {
        let edge = comptime!(TILE + kw - 1);
        let cells = comptime!((TILE + kw - 1) * (TILE + kh - 1));
        let mut tile = Shared::<[f32]>::new_slice(cells);
        let plane = grid.cube_z() as i32 * width * height;
        let ox = grid.cube_x() as i32 * comptime!(TILE as i32) - comptime!((kw / 2) as i32);
        let oy = grid.cube_y() as i32 * comptime!(TILE as i32) - comptime!((kh / 2) as i32);
        let mut i = UNIT_POS as usize;
        while i < cells {
            let column = ox + (i % edge) as i32;
            let row = oy + (i / edge) as i32;
            tile[i] = pixel(input, plane, width, height, column, row, outside, border);
            i += comptime!(TILE * TILE);
        }
        sync_cube();

        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x < width && y < height {
            let base = UNIT_POS_Y as usize * edge + UNIT_POS_X as usize;
            let mut sum = 0.0f32;
            #[unroll(kw * kh <= FILTER_MAX_UNROLLED_TAPS)]
            for j in 0..kh {
                #[unroll(kw * kh <= FILTER_MAX_UNROLLED_TAPS)]
                for i in 0..kw {
                    sum += tile[base + j * edge + i] * weights[j * kw + i];
                }
            }
            output[(plane + y * width + x) as usize] = sum;
        }
    }

    /// A filter of any size, reading every tap from the image.
    ///
    /// One launch visits the taps `from..to`, row by row, so that no cube runs
    /// for long; the output holds the sum of the ones before.
    #[cube(launch_unchecked)]
    pub fn filter_direct_kernel(
        grid: Grid,
        input: &Tensor<f32>,
        weights: &Tensor<f32>,
        output: &mut Tensor<f32>,
        width: i32,
        height: i32,
        kw: i32,
        kh: i32,
        from: i32,
        to: i32,
        outside: f32,
        #[comptime] border: Border,
    ) {
        let x = grid.unit_x() as i32;
        let y = grid.unit_y() as i32;
        if x >= width || y >= height {
            terminate!();
        }
        let plane = grid.cube_z() as i32 * width * height;
        let index = (plane + y * width + x) as usize;
        let mut sum = 0.0f32;
        if from > 0 {
            sum = output[index];
        }
        let left = x - kw / 2i32;
        let mut row = y - kh / 2i32 + from / kw;
        let mut i = from % kw;
        for t in from..to {
            let v = pixel(input, plane, width, height, left + i, row, outside, border);
            sum += v * weights[t as usize];
            i += 1;
            if i == kw {
                i = 0;
                row += 1;
            }
        }
        output[index] = sum;
    }
}

/// Filters every plane of `input`, as the CPU backend's `convolve_2d` and
/// `cv2.filter2D`: a correlation, the kernel is not flipped.
///
/// * `kernel`: `[height, width]`, any size, its anchor at
///   `(width / 2, height / 2)`
///
/// `cv2.filter2D` has no `Wrap` and a constant border of 0 only; padding the
/// image with `cv2.copyMakeBorder` gives the others. A shader is compiled per
/// kernel size up to about 49x49; larger ones share a slower one.
pub fn convolve_2d(
    ctx: &AdvancedContext,
    input: &TensorHandle,
    kernel: &TensorHandle,
    border_mode: BorderMode<f32>,
) -> crate::Result<TensorHandle> {
    let client = ctx.client();
    let (c, h, w) = image_shape(input, "convolve_2d input")?;
    let (kh, kw) = match kernel.shape()[..] {
        [kh, kw] if kh * kw > 0 => (kh, kw),
        _ => {
            return Err(crate::Error::InvalidInput(format!(
                "convolve_2d kernel must be [height, width] and not empty, got {:?}",
                kernel.shape()
            )));
        }
    };
    check_len(kernel.shape(), "convolve_2d kernel")?;
    let output = proto::empty(client, input.shape().clone(), f32_storage());
    if c * h * w == 0 {
        return Ok(output);
    }
    let cubes = tile_cubes(c, h, w, "convolve_2d input")?;
    let (border, outside) = split_border(border_mode);
    if (TILE + kw - 1).saturating_mul(TILE + kh - 1) <= TILE_SMEM {
        let input = proto::packed(client, input);
        let kernel = proto::packed(client, kernel);
        launch::run(
            client,
            Kernel::new("filter::filter_tile_kernel").variant(variant((kw, kh, border))),
            1,
            cubes,
            |cubes, grid| unsafe {
                filter::filter_tile_kernel::launch_unchecked(
                    client,
                    cubes,
                    tile_dim(),
                    grid,
                    input.clone().into_arg(),
                    kernel.clone().into_arg(),
                    output.clone().into_arg(),
                    w as i32,
                    h as i32,
                    outside,
                    kw,
                    kh,
                    border,
                )
            },
        );
    } else {
        let input = proto::packed(client, input);
        let kernel = proto::packed(client, kernel);
        let name = Kernel::new("filter::filter_direct_kernel").variant(variant(border));
        for (from, to) in tap_ranges(kw * kh) {
            launch::run(
                client,
                name,
                to - from,
                cubes.clone(),
                |cubes, grid| unsafe {
                    filter::filter_direct_kernel::launch_unchecked(
                        client,
                        cubes,
                        tile_dim(),
                        grid,
                        input.clone().into_arg(),
                        kernel.clone().into_arg(),
                        output.clone().into_arg(),
                        w as i32,
                        h as i32,
                        kw as i32,
                        kh as i32,
                        from as i32,
                        to as i32,
                        outside,
                        border,
                    )
                },
            );
        }
    }
    Ok(output)
}
