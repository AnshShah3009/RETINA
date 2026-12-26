// Point-cloud sprite renderer.
//
// One quad per point, with the sprite's corners discarded in the fragment stage.
// A cloud is a bag of independent samples, so there is no meshing and no
// lighting; what matters is that a dense cloud does not turn into a solid block,
// which is what the round sprite buys.
//
// The host does the camera arithmetic (`projection.rs`), where it is tested
// without a GPU. `clip_from_world` is stored in columns, as WGSL expects, and
// gives the depth in front of the camera as `w`.

struct Uniforms {
    clip_from_world: mat4x4<f32>,
    pixel_size: vec2<f32>,
    point_radius: f32,
    _pad: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) has_color: f32,
};

struct VertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) sprite_uv: vec2<f32>,
};

const CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
    vec2<f32>(-1.0,  1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0,  1.0),
);

@vertex
fn vs_main(input: VertexIn, @builtin(vertex_index) vi: u32) -> VertexOut {
    let corner = CORNERS[vi];

    let center = uniforms.clip_from_world * vec4<f32>(input.position, 1.0);

    // `point_radius` is a radius in **pixels**, and NDC is the screen: it spans
    // -1..1 across each axis regardless of how far away the point is. So the
    // conversion is simply radius_px / (pixels_along_that_axis / 2), with no
    // depth term, and each axis divides by its *own* half extent so a sprite
    // stays circular in pixels on a non-square viewport.
    //
    // Four versions of this line, all measured:
    //
    // - `point_radius * 0.02 / depth` gave 0.024 NDC at depth 2.5 - under half a
    //   pixel, so 16,826 points rendered 50 lit pixels.
    // - `point_radius / (depth * viewport.x)` divided by a uniform that carried
    //   `(1, 1)`, the *NDC half-extent*, not a pixel count. At depth 2.5 that
    //   gave 1.2 NDC: a 192 px disc on a 320 px canvas, which filled the frame
    //   and read as one huge semicircle.
    // - `point_radius / (depth * half_width)` fixed the units but kept the depth
    //   divide, so a point asked to be 4 px across came out 1.6 px.
    // - `point_radius / half_width`, then scaled by `* half_width` again in the
    //   offset below, cancelled the two conversions: the offset that survived
    //   the perspective divide was `point_radius` in NDC, i.e.
    //   `point_radius * (width / 2)` pixels. Measured on a 640x480 viewport with
    //   a single point at radius 4 px: the sprite covered the whole frame
    //   (640 x 480 px, ~300k lit pixels) instead of 8 x 8 px. The y axis was
    //   additionally off by `height / width` (480 px tall instead of 8) because
    //   it used the x half-extent.
    //
    // Dividing by depth would be right for a constant *physical* size - the same
    // size in metres at any distance. A viewer slider labelled in pixels wants a
    // constant *screen* size, and NDC already is the screen.
    let half_width = max(uniforms.pixel_size.x * 0.5, 1.0);
    let half_height = max(uniforms.pixel_size.y * 0.5, 1.0);
    let radius_ndc_x = uniforms.point_radius / half_width;
    let radius_ndc_y = uniforms.point_radius / half_height;

    // The rasteriser divides by `w`, so it must not be done here. The sprite
    // offset is a size on the screen: scaled by `w`, it survives that divide as
    // the same number of pixels at every depth.
    let offset = corner * vec2<f32>(radius_ndc_x, radius_ndc_y) * center.w;

    // Everything in front of the camera is visible, at any scale: clip space
    // keeps `0 <= z <= w`, and `z / w = depth / (depth + 1)` runs from 0 at the
    // camera to 1 at infinity. Fixed near and far planes cannot serve a scan of
    // a coin and one of a city alike. The value grows with the depth, which is
    // what the depth buffer needs. A point behind the camera has `w < 0` and is clipped.
    let depth = max(center.w, 0.0);
    let z = depth * depth / (depth + 1.0);

    var out: VertexOut;
    out.clip_position = vec4<f32>(center.xy + offset, z, center.w);
    out.sprite_uv = corner;
    // Points with no colour of their own are drawn slightly translucent, which
    // distinguishes an inferred colour from a real one at a glance.
    out.color = vec4<f32>(input.color, select(1.0, 0.85, input.has_color < 0.5));
    return out;
}

// The disc without the soft edge, for a pass with a depth buffer: a translucent
// edge would be written there like the rest and hide what comes after it.
@fragment
fn fs_hard_edge(input: VertexOut) -> @location(0) vec4<f32> {
    if dot(input.sprite_uv, input.sprite_uv) > 1.0 {
        discard;
    }
    return input.color;
}

@fragment
fn fs_main(input: VertexOut) -> @location(0) vec4<f32> {
    // Round sprite: samples outside the disc are discarded rather than drawn as a
    // square, which is what stops overlapping points from forming a grid.
    let d2 = dot(input.sprite_uv, input.sprite_uv);
    if d2 > 1.0 {
        discard;
    }
    // A soft edge so points blend rather than tile.
    let alpha = input.color.a * (1.0 - smoothstep(0.6, 1.0, d2));
    return vec4<f32>(input.color.rgb, alpha);
}
