//! From the camera to the matrix the point shader multiplies with.
//!
//! This is the one place that knows both memory layouts and the shape of the
//! canvas, and it needs no GPU, so it can be tested without one.
//! `tests/sprite_geometry.rs` includes this file to feed the shader the way the
//! renderer does.

/// The matrix `clip_from_world` of `point_cloud.wgsl`.
///
/// `view` holds rows: `clip[i] = sum_j view[i][j] * p[j]`, with the depth in
/// front of the camera as `clip[3]`. WGSL stores columns, so the result is
/// transposed: `result[j][i]` belongs to row `i` and column `j`.
///
/// Clip space spans -1..1 along both sides of the canvas, whatever their
/// lengths. The longer side is therefore scaled down, so that a sphere is drawn
/// round and the field of view of `view` is that of the shorter side: what fits
/// a square canvas fits every other one as well.
pub(crate) fn clip_from_world(view: &[[f32; 4]; 4], canvas: [f32; 2]) -> [[f32; 4]; 4] {
    let [width, height] = canvas;
    let side = width.min(height);
    let scale = [side / width, side / height, 1.0, 1.0];
    std::array::from_fn(|column| std::array::from_fn(|row| view[row][column] * scale[row]))
}
