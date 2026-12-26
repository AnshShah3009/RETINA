use crate::{BackendType, DeviceId, Result};
use cv_core::{Float, Tensor, storage::Storage};

/// Resampling filter.
///
/// # `Linear` is a *bilinear point sample*, not an area average — and that
/// matters when **downscaling**.
///
/// Verified against OpenCV 4.13 on an exact 2x downscale (48x36 -> 24x18) of a
/// sinusoid, row 0:
///
/// ```text
/// src row0       : 127 153 177 198 214 224 227 224 214 198 177 153 127
/// this crate     : 127 178 215 227 211 172 120  71  37  28  47  88 141
/// cv2 INTER_LINEAR: 148 194 222 224 200 157 106  60  33  31  54  97 148
/// cv2 INTER_AREA  : 148 194 222 224 200 157 106  60  33  31  54  97 148
/// ```
///
/// `this[0] == src[0,0]` exactly: this samples the source at the output pixel's
/// mapped coordinate. OpenCV's two algorithms agree with each other to `0.0` here
/// while both differ from this crate by 21 levels, and the amplitudes match
/// (peak-to-peak 199 vs 193), so **both do filter** — the difference is where the
/// filter is centred, not whether there is one.
///
/// Consequences, which are why this is documented rather than left implicit:
///
/// * For **upscaling** this is the right choice and is not a defect.
/// * For **downscaling** it **aliases**: on the 2x case above it discards 3 of every
///   4 source pixels. OpenCV offers `INTER_AREA` for this reason; there is no `Area`
///   variant here.
///
/// Everything downstream of a resize inherits this, so a caller reducing resolution
/// should be aware that fine detail above the output Nyquist rate is not averaged
/// out. Whether to add an area-average variant, or to match OpenCV by changing
/// `Linear`, is an open design decision — see `docs/PARITY.md`. Adding the variant is
/// additive and safe; changing `Linear` is not, because it would alter every
/// existing caller that upscales with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    Nearest,
    Linear,
    Cubic,
    Lanczos,
}

/// Checks that each row of a point tensor holds the four values of a
/// homogeneous point.
pub(crate) fn check_homogeneous_points(shape: &cv_core::TensorShape) -> Result<()> {
    if shape.len() != shape.height * 4 {
        return Err(crate::Error::InvalidInput(format!(
            "expected N homogeneous points of 4 values, got {} points in {} values",
            shape.height,
            shape.len()
        )));
    }
    Ok(())
}

/// OpenCV's bilateral kernel radius: `d / 2` for `d > 0`, otherwise
/// `cvRound(1.5 * sigma_space)` (half to even), and never below 1. As in
/// OpenCV, a non-positive (or NaN) `sigma_space` counts as 1 here too.
pub(crate) fn bilateral_radius(d: i32, sigma_space: f32) -> i32 {
    let radius = if d > 0 {
        d / 2
    } else {
        let sigma = if sigma_space > 0.0 { sigma_space } else { 1.0 };
        (f64::from(sigma) * 1.5).round_ties_even() as i32
    };
    radius.max(1)
}

/// A unified context for executing compute operations.
///
/// This trait abstracts over different compute backends (CPU, CUDA, Vulkan/WebGPU),
/// allowing high-level algorithms to be written in a backend-agnostic way.
pub trait ComputeContext: Send + Sync {
    /// Get the backend type of this context
    fn backend_type(&self) -> BackendType;

    /// Get the unique device ID
    fn device_id(&self) -> DeviceId;

    /// Wait for all pending operations to complete
    fn wait_idle(&self) -> Result<()>;

    /// Get the index of the last submitted GPU operation
    fn last_submission_index(&self) -> crate::SubmissionIndex;

    // --- Core Operations ---

    /// Execute a 2D convolution
    fn convolve_2d<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        kernel: &Tensor<T, S>,
        border_mode: BorderMode<T>,
    ) -> Result<Tensor<T, S>>;

    /// Execute a generic compute shader/kernel
    ///
    /// * `name`: Name of the kernel (e.g., "gaussian_blur")
    /// * `buffers`: List of buffers (input/output)
    /// * `uniforms`: Uniform data (constants)
    /// * `workgroups`: (x, y, z) dispatch size. No axis may exceed 65535. The
    ///   built-in 1-D kernels (e.g. `"threshold"`, `"color_cvt"`) linearise a
    ///   2-D grid, so size them with
    ///   [`crate::gpu_kernels::dispatch_1d`]`(invocations, 64)`; the packed u8
    ///   kernels handle four pixels per invocation, so `invocations` is
    ///   `len.div_ceil(4)`.
    fn dispatch<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        name: &str,
        buffers: &[&Tensor<u8, S>],
        uniforms: &[u8],
        workgroups: (u32, u32, u32),
    ) -> Result<()>;

    /// Execute a threshold operation
    fn threshold<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        thresh: T,
        max_value: T,
        typ: ThresholdType,
    ) -> Result<Tensor<T, S>>;

    /// Execute a Sobel operator, repeating the edge pixel outside the image.
    /// See [`sobel_with_border`](Self::sobel_with_border).
    fn sobel<
        T: Float + bytemuck::Pod + std::fmt::Debug + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        dx: i32,
        dy: i32,
        ksize: usize,
    ) -> Result<(Tensor<T, S>, Tensor<T, S>)> {
        self.sobel_with_border(input, dx, dy, ksize, BorderMode::Replicate)
    }

    /// First derivatives in x and y, each plane on its own, reading outside the
    /// image as `border` says. `BorderMode::Reflect101` is OpenCV's default.
    ///
    /// The GPU does `ksize` 3 with `dx = dy = 1` and returns
    /// [`Error::NotSupported`](crate::Error::NotSupported) otherwise.
    ///
    /// ```
    /// use cv_core::{CpuTensor, TensorShape, storage::Storage};
    /// use cv_hal::context::{BorderMode, ComputeContext};
    ///
    /// let row = CpuTensor::from_vec(vec![1.0f32, 2.0, 4.0], TensorShape::new(1, 1, 3)).unwrap();
    /// let cpu = cv_hal::cpu::CpuBackend::new().unwrap();
    /// let (gx, _) = cpu.sobel_with_border(&row, 1, 1, 3, BorderMode::Wrap).unwrap();
    /// assert_eq!(gx.storage.as_slice().unwrap(), [-8.0, 12.0, -4.0]);
    /// ```
    fn sobel_with_border<
        T: Float + bytemuck::Pod + std::fmt::Debug + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        dx: i32,
        dy: i32,
        ksize: usize,
        border: BorderMode<T>,
    ) -> Result<(Tensor<T, S>, Tensor<T, S>)>;

    /// Execute Canny edge detection
    fn canny<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        low_threshold: T,
        high_threshold: T,
    ) -> Result<Tensor<T, S>>;

    /// Execute Hough line transform
    fn hough_lines<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        rho: T,
        theta: T,
        threshold: u32,
    ) -> Result<Vec<cv_core::HoughLine>>;

    /// Circles in a single-channel image, as `cv2.HoughCircles` with
    /// `HOUGH_GRADIENT` finds them.
    ///
    /// `input` is the image itself, not its edges: Canny runs inside. Its values
    /// are rounded and saturated to 0..=255. A pixel with an infinite or NaN
    /// value next to it, or its own, is no edge.
    ///
    /// Radii are truncated to integers. `max_radius` 0 stands for the longer
    /// side of the image, and one that is not above `min_radius` for
    /// `min_radius + 2`. A circle needs more than `threshold` votes for its
    /// centre and more than `threshold` edge pixels around it; the latter are
    /// its `score`. The other parameters are those of
    /// [`HoughCirclesParams::default`]; the backends take them all in
    /// [`crate::cpu::hough_gradient::hough_circles`] and
    /// [`crate::gpu_kernels::hough_circles::hough_circles_gradient`].
    ///
    /// The strongest circle comes first. All backends return the same.
    ///
    /// # Errors
    ///
    /// More than one channel, or a radius that is negative or NaN.
    fn hough_circles<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        min_radius: T,
        max_radius: T,
        threshold: u32,
    ) -> Result<Vec<cv_core::HoughCircle>>;

    /// Template matching
    fn match_template<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + 'static,
        OS: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        image: &Tensor<T, S>,
        template: &Tensor<T, S>,
        method: TemplateMatchMethod,
    ) -> Result<Tensor<T, OS>>;

    /// Execute a morphological operation
    fn morphology<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        input: &Tensor<u8, S>,
        typ: MorphologyType,
        kernel: &Tensor<u8, S>,
        iterations: u32,
    ) -> Result<Tensor<u8, S>>;

    /// Execute a warp operation (affine or perspective)
    fn warp<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        matrix: &[[T; 3]; 3],
        new_shape: (usize, usize),
        typ: WarpType,
    ) -> Result<Tensor<T, S>>;

    /// Execute Non-Maximum Suppression
    fn nms<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        threshold: T,
        window_size: usize,
    ) -> Result<Tensor<T, S>>;

    /// Execute Bounding Box NMS
    /// input: (N, 5) tensor [x1, y1, x2, y2, score]
    fn nms_boxes<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        iou_threshold: T,
    ) -> Result<Vec<usize>>;

    /// Execute Rotated Bounding Box NMS
    /// input: (N, 6) tensor [cx, cy, w, h, angle, score]
    fn nms_rotated_boxes<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        iou_threshold: T,
    ) -> Result<Vec<usize>>;

    /// Execute Polygon NMS
    /// input: list of polygons, list of scores
    fn nms_polygons<T: Float + 'static>(
        &self,
        polygons: &[cv_core::Polygon],
        scores: &[T],
        iou_threshold: T,
    ) -> Result<Vec<usize>>;

    /// Transform a point cloud of homogeneous points: `(1, N, 4)`, each row
    /// `(x, y, z, w)`. Rows of another length are an `InvalidInput` error.
    fn pointcloud_transform<
        T: Float + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        points: &Tensor<T, S>,
        transform: &[[T; 4]; 4],
    ) -> Result<Tensor<T, S>>;

    /// Compute normals for a point cloud
    fn pointcloud_normals<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        points: &Tensor<T, S>,
        k_neighbors: u32,
    ) -> Result<Tensor<T, S>>;

    /// TSDF Volume Integration
    fn tsdf_integrate<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        depth_image: &Tensor<T, S>,
        camera_pose: &[[T; 4]; 4],
        intrinsics: &[T; 4],
        voxel_volume: &mut Tensor<T, S>,
        voxel_size: T,
        truncation: T,
    ) -> Result<()>;

    /// Execute object detection (e.g., via a loaded ONNX/TensorRT model)
    fn detect_objects<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        threshold: T,
    ) -> Result<Vec<cv_core::Detection>>;

    /// Render a TSDF volume from `camera_pose` (world to camera).
    ///
    /// Returns a planar `(4, height, width)` tensor: the camera-frame Z of the
    /// surface, as `tsdf_integrate` takes it, then the world-frame normal. A
    /// ray without a surface is 0 in every plane. `depth_range` bounds the
    /// march along the ray.
    #[allow(clippy::too_many_arguments)]
    fn tsdf_raycast<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        tsdf_volume: &Tensor<T, S>,
        camera_pose: &[[T; 4]; 4],
        intrinsics: &[T; 4],
        image_size: (u32, u32),
        depth_range: (T, T),
        voxel_size: T,
        truncation: T,
    ) -> Result<Tensor<T, S>>;

    fn tsdf_extract_mesh<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        tsdf_volume: &Tensor<T, S>,
        voxel_size: T,
        iso_level: T,
        max_triangles: u32,
    ) -> Result<Vec<crate::gpu_kernels::marching_cubes::Vertex>>;

    fn optical_flow_lk<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        prev_pyramid: &[Tensor<T, S>],
        next_pyramid: &[Tensor<T, S>],
        points: &[[T; 2]],
        window_size: usize,
        max_iters: u32,
    ) -> Result<Vec<[T; 2]>>;

    /// Color space conversion
    fn cvt_color<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        code: ColorConversion,
    ) -> Result<Tensor<T, S>>;

    /// Resize an image
    fn resize<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        new_shape: (usize, usize),
    ) -> Result<Tensor<T, S>>;

    /// Resize with an explicit interpolation mode.
    ///
    /// [`Self::resize`] takes no mode, so every backend picks its own default.
    /// That is a problem wherever a result has to be reproducible across
    /// backends: `Orb::detect_ctx` builds its pyramid through this call and the
    /// CPU detector resamples with the `Triangle` filter, so the two produce
    /// different corners from identical pixels no matter what happens downstream.
    /// A caller that needs a specific resampling has no way to ask for one.
    ///
    /// The default of [`Self::resize`] is unchanged; this is additive.
    ///
    /// Not yet overridden by any backend. `cv-hal` takes `image` as a
    /// dev-dependency only, so a backend implementation would either promote it
    /// to a runtime dependency - putting an image library into a hardware
    /// abstraction layer, which it should not carry - or hand-roll the
    /// convolution, which is exactly the kind of divergence this method is meant
    /// to remove. The right resolution is for the resampling to live in
    /// `cv-core`, where both the HAL and the feature detectors can use it; that
    /// is a larger refactor than a missing default argument, so the method
    /// exists and defaults to `resize` until then.
    fn resize_with<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        new_shape: (usize, usize),
        interpolation: Interpolation,
    ) -> Result<Tensor<T, S>> {
        // Backends that cannot honour the mode still have to do something, and
        // silently substituting a different filter would reproduce the very
        // divergence this method exists to remove.
        let _ = interpolation;
        self.resize(input, new_shape)
    }

    /// Create an image pyramid level (downsample)
    fn pyramid_down<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
    ) -> Result<Tensor<T, S>>;

    /// Bilateral filter of a single-channel image, with the kernel of
    /// `cv2.bilateralFilter` on a `CV_32FC1` image.
    ///
    /// The kernel is the disc of offsets within the radius: `d / 2`, or
    /// `cvRound(1.5 * sigma_space)` when `d <= 0`, and at least 1. The border is
    /// reflect-101 and the result is not rounded. `sigma_color` is in the
    /// image's own units. With a sigma that is not positive the result is a copy
    /// of the input, as in OpenCV 4.13.
    fn bilateral_filter<
        T: Float + bytemuck::Pod + bytemuck::Zeroable + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        d: i32,
        sigma_color: T,
        sigma_space: T,
    ) -> Result<Tensor<T, S>>;

    /// FAST Keypoint Detection
    /// Returns a score map (1 channel, same size as input)
    fn fast_detect<
        T: Float + bytemuck::Pod + bytemuck::Zeroable + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        threshold: T,
        non_max_suppression: bool,
    ) -> Result<Tensor<T, S>>;

    /// Gaussian blur, repeating the edge pixel outside the image. See
    /// [`gaussian_blur_with_border`](Self::gaussian_blur_with_border).
    fn gaussian_blur<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        sigma: T,
        k_size: usize,
    ) -> Result<Tensor<T, S>> {
        self.gaussian_blur_with_border(input, sigma, k_size, BorderMode::Replicate)
    }

    /// Gaussian blur of each plane, reading outside the image as `border` says.
    /// `BorderMode::Reflect101` is OpenCV's default.
    ///
    /// ```
    /// use cv_core::{CpuTensor, TensorShape, storage::Storage};
    /// use cv_hal::context::{BorderMode, ComputeContext};
    ///
    /// let flat = CpuTensor::from_vec(vec![9.0f32; 12], TensorShape::new(1, 3, 4)).unwrap();
    /// let cpu = cv_hal::cpu::CpuBackend::new().unwrap();
    /// let blur = |border| cpu.gaussian_blur_with_border(&flat, 1.0, 5, border).unwrap();
    /// let mirrored = blur(BorderMode::Reflect101);
    /// assert!(mirrored.storage.as_slice().unwrap().iter().all(|v| (v - 9.0).abs() < 1e-5));
    /// let black_outside = blur(BorderMode::Constant(0.0));
    /// assert!(black_outside.storage.as_slice().unwrap()[0] < 5.0);
    /// ```
    fn gaussian_blur_with_border<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        sigma: T,
        k_size: usize,
        border: BorderMode<T>,
    ) -> Result<Tensor<T, S>>;

    /// Elementwise Subtraction (A - B)
    /// Input: Signed output often needed for DoG, but we might use f32 or i16.
    /// For SIFT DoG, we usually use f32.
    fn subtract<
        T: Float + 'static + bytemuck::Pod + std::fmt::Debug,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        a: &Tensor<T, S>,
        b: &Tensor<T, S>,
    ) -> Result<Tensor<T, S>>;

    /// Feature Matching
    fn match_descriptors<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        query: &Tensor<u8, S>,
        train: &Tensor<u8, S>,
        ratio_threshold: f32,
    ) -> Result<cv_core::Matches>;

    /// SIFT Local Extrema Detection
    /// Finds local maxima/minima in 3x3x3 scale-space neighborhood.
    /// Returns a U8 score map on CPU for refinement.
    fn sift_extrema<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        dog_prev: &Tensor<T, S>,
        dog_curr: &Tensor<T, S>,
        dog_next: &Tensor<T, S>,
        threshold: T,
        edge_threshold: T,
    ) -> Result<Tensor<u8, cv_core::storage::CpuStorage<u8>>>;

    /// SIFT descriptors of keypoints in `image`, one layer of a scale space:
    /// 128 bytes each, in OpenCV's order, up to the rounding of angles.
    ///
    /// Positions are pixels of `image`, `KeyPoint::size` is the blur of the
    /// keypoint in those pixels (half of OpenCV's size) and `KeyPoint::angle`
    /// is in degrees, from x towards y. A keypoint whose window holds no pixel
    /// has a descriptor of zeros.
    fn compute_sift_descriptors<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        image: &Tensor<T, S>,
        keypoints: &cv_core::KeyPoints,
    ) -> Result<cv_core::Descriptors>;

    /// ICP Point Correspondence
    /// Finds nearest neighbors from src points to tgt points
    fn icp_correspondences<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        src: &Tensor<T, S>,
        tgt: &Tensor<T, S>,
        max_dist: T,
    ) -> Result<Vec<(usize, usize, T)>>;

    /// ICP Jacobian Accumulation
    /// Accumulates J^T * J and J^T * r for point-to-plane ICP
    fn icp_accumulate<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        source: &Tensor<T, S>,
        target: &Tensor<T, S>,
        target_normals: &Tensor<T, S>,
        correspondences: &[(u32, u32)],
        transform: &nalgebra::Matrix4<T>,
    ) -> Result<(nalgebra::Matrix6<T>, nalgebra::Vector6<T>)>;

    /// The normal equations `(J^T J, J^T r)` of one dense point-to-plane ICP
    /// step between two depth images of the same camera.
    ///
    /// * `source_depth`: `(1, H, W)`, camera z. A value that is not positive and
    ///   finite is missing.
    /// * `target_data`: `(1, H, W)` depth, whose normals are then taken from
    ///   central differences, or a planar `(4, H, W)` image of depth and normal,
    ///   as [`Self::tsdf_raycast`] returns. The normals must be in the frame of
    ///   the target camera. The size may differ from that of the source.
    /// * `intrinsics`: `[fx, fy, cx, cy]` of both images.
    /// * `initial_guess`: the affine transform that moves points of the source
    ///   camera into the target camera.
    ///
    /// Each source point is moved, projected, and paired with the target pixel it
    /// falls on. A pair counts if the points are within `max_dist` and the
    /// surfaces within `max_angle` radians. With `p` the moved source point and
    /// `q`, `n` the target point and unit normal, its row is `J = [n, p x n]`
    /// (translation first) and `r = n . (p - q)`. The step `x = [v, w]` solves
    /// `J^T J x = -J^T r` and is applied on the left: `exp(x) * initial_guess`.
    /// The trace of the upper left 3x3 block is the number of pairs; without a
    /// pair the system is zero.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for other channel counts, a focal length of zero, values
    /// that are not finite, or a negative `max_dist`.
    fn dense_icp_step<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        source_depth: &Tensor<T, S>,
        target_data: &Tensor<T, S>,
        intrinsics: &[T; 4],
        initial_guess: &nalgebra::Matrix4<T>,
        max_dist: T,
        max_angle: T,
    ) -> Result<(nalgebra::Matrix6<T>, nalgebra::Vector6<T>)>;

    /// AKAZE Non-linear Diffusion step
    fn akaze_diffusion<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        k: T,
        tau: T,
        diffusivity: DiffusivityType,
    ) -> Result<Tensor<T, S>>;

    /// AKAZE Derivatives and Hessian Determinant
    #[allow(clippy::type_complexity)]
    fn akaze_derivatives<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
    ) -> Result<(Tensor<T, S>, Tensor<T, S>, Tensor<T, S>)>;

    /// Compute AKAZE Contrast K factor (70th percentile)
    fn akaze_contrast_k<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
    ) -> Result<T>;

    /// Sparse Matrix-Vector Multiply (y = A * x)
    fn spmv<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        row_ptr: &[u32],
        col_indices: &[u32],
        values: &[T],
        x: &Tensor<T, S>,
    ) -> Result<Tensor<T, S>>;

    fn mog2_update<
        T: Float + bytemuck::Pod + 'static,
        S1: Storage<T> + 'static,
        S2: Storage<u32> + 'static,
    >(
        &self,
        frame: &Tensor<T, S1>,
        model: &mut Tensor<T, S1>,
        mask: &mut Tensor<u32, S2>,
        params: &Mog2Params<T>,
    ) -> Result<()>;

    /// Compute disparity map from stereo pairs
    fn stereo_match<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + 'static,
        OS: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        left: &Tensor<T, S>,
        right: &Tensor<T, S>,
        params: &StereoMatchParams,
    ) -> Result<Tensor<T, OS>>;

    /// Disparities of the left image of a rectified pair by semi-global
    /// matching, NaN where there is no trusted match.
    ///
    /// Without any filter: cv-calib3d's `SgmMatcher` adds a median and removes
    /// small islands. That matcher is also the implementation for the CPU,
    /// where this returns [`Error::NotSupported`](crate::Error::NotSupported).
    ///
    /// # Errors
    ///
    /// Images that differ in size or have more than one channel, penalties out
    /// of range, or more than the device can take: 1024 disparities, or a
    /// buffer beyond its limits.
    fn stereo_sgm<
        S: Storage<u8> + 'static,
        OS: Storage<f32> + cv_core::StorageFactory<f32> + 'static,
    >(
        &self,
        _left: &Tensor<u8, S>,
        _right: &Tensor<u8, S>,
        _params: &StereoSgmParams,
    ) -> Result<Tensor<f32, OS>> {
        Err(crate::Error::NotSupported(
            "stereo_sgm runs on a GPU; cv-calib3d's SgmMatcher has it on the CPU".into(),
        ))
    }

    /// Triangulate 3D points from 2D correspondences
    fn triangulate_points<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + 'static,
        OS: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        proj_left: &[[T; 4]; 3],
        proj_right: &[[T; 4]; 3],
        points_left: &Tensor<T, S>,
        points_right: &Tensor<T, S>,
    ) -> Result<Tensor<T, OS>>;

    /// Accelerated chessboard corner detection
    fn find_chessboard_corners<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        image: &Tensor<T, S>,
        pattern_size: (usize, usize),
    ) -> Result<Vec<cv_core::KeyPoint>>;

    /// Execute a remap operation
    fn remap<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
        S2: Storage<f32> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        map_x: &Tensor<f32, S2>,
        map_y: &Tensor<f32, S2>,
        interpolation: Interpolation,
        border_mode: BorderMode<T>,
    ) -> Result<Tensor<T, S>>;

    /// Execute an undistort operation
    #[allow(clippy::too_many_arguments)]
    fn undistort<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        intrinsics: &cv_core::CameraIntrinsics,
        distortion: &cv_core::Distortion,
        rectification: &nalgebra::Matrix3<f64>,
        new_intrinsics: &cv_core::CameraIntrinsics,
        interpolation: Interpolation,
        border_mode: BorderMode<T>,
    ) -> Result<Tensor<T, S>>;
}

/// Parameters of the gradient Hough transform for circles, with the meaning
/// that `cv2.HoughCircles(.., HOUGH_GRADIENT, ..)` gives them.
///
/// OpenCV turns a negative `maxRadius` into a search for centres alone; that is
/// not available here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HoughCirclesParams {
    /// Pixels per cell of the grid that centres are counted in, at least 1.
    /// Smaller positive values count as 1.
    pub dp: f32,
    /// Least distance between the centres of two circles. The one with fewer
    /// votes goes.
    pub min_dist: f32,
    /// Upper threshold of Canny (`param1`); the lower one is half of it.
    pub canny_threshold: u32,
    /// Votes that a centre and a radius must exceed (`param2`).
    pub acc_threshold: u32,
    pub min_radius: u32,
    /// 0 for the longer side of the image. `min_radius + 2` if it is positive
    /// and not above `min_radius`.
    pub max_radius: u32,
}

impl Default for HoughCirclesParams {
    /// OpenCV's defaults, and a `min_dist` of 10, for which it has none.
    fn default() -> Self {
        Self {
            dp: 1.0,
            min_dist: 10.0,
            canny_threshold: 100,
            acc_threshold: 100,
            min_radius: 0,
            max_radius: 0,
        }
    }
}

impl HoughCirclesParams {
    /// The parameters of [`ComputeContext::hough_circles`].
    pub(crate) fn with_radii(min_radius: f32, max_radius: f32, threshold: u32) -> Result<Self> {
        for radius in [min_radius, max_radius] {
            if radius.is_nan() || radius < 0.0 {
                return Err(crate::Error::InvalidInput(format!(
                    "hough_circles: a radius cannot be {radius}"
                )));
            }
        }
        Ok(Self {
            acc_threshold: threshold,
            min_radius: min_radius as u32,
            max_radius: max_radius as u32,
            ..Self::default()
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StereoMatchParams {
    pub method: StereoMatchMethod,
    pub min_disparity: i32,
    /// How many disparities to try, from `min_disparity` up.
    pub num_disparities: i32,
    /// Samples per side of the matching window.
    pub block_size: usize,
}

impl StereoMatchParams {
    /// Refuse a method that no backend implements, rather than answer with
    /// another one.
    pub(crate) fn require_block_matching(&self) -> Result<()> {
        match self.method {
            StereoMatchMethod::BlockMatching => Ok(()),
            StereoMatchMethod::SemiGlobalMatching => Err(crate::Error::NotSupported(
                "stereo_match has no semi-global matching; see stereo_sgm and cv-calib3d's SgmMatcher"
                    .into(),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StereoMatchMethod {
    /// Lowest sum of absolute differences over the window.
    BlockMatching,
    /// `stereo_match` returns `Error::NotSupported`, since the method has other
    /// parameters: see [`ComputeContext::stereo_sgm`].
    SemiGlobalMatching,
}

/// Parameters of [`ComputeContext::stereo_sgm`], with the meaning that
/// `SgmMatcher` in cv-calib3d gives them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StereoSgmParams {
    pub min_disparity: i32,
    /// The last disparity that is tried.
    pub max_disparity: i32,
    /// Penalty for a change by one between neighbours, in differing census
    /// bits (a pixel has 32).
    pub p1: u32,
    /// Penalty for a larger change, at least `p1` and at most
    /// [`Self::MAX_P2`]. An edge in the left image lowers it, down to `p1`.
    pub p2: u32,
    /// By how many percent the second-best match must be worse than the best.
    pub uniqueness_ratio: u32,
    /// Largest allowed difference between the disparities found from the left
    /// and from the right image. `None` skips this check.
    pub max_left_right_difference: Option<u32>,
}

impl StereoSgmParams {
    /// Largest `p2`: eight path costs must fit a 16-bit sum.
    pub const MAX_P2: u32 = 4000;
    /// Rows that are matched together. The vertical and diagonal paths start
    /// anew in each of these bands. The backends share it, since the result
    /// depends on it.
    pub const BAND_ROWS: usize = 32;
    /// Rows beyond a band in which those paths settle.
    pub const LEAD_ROWS: usize = 8;
    /// The difference in brightness that halves `p2`.
    const EDGE: u32 = 10;

    /// Refuses penalties that do not fit.
    pub fn validate(&self) -> Result<()> {
        if self.p1 > self.p2 || self.p2 > Self::MAX_P2 {
            return Err(crate::Error::InvalidInput(format!(
                "semi-global matching needs p1 <= p2 <= {}, got {} and {}",
                Self::MAX_P2,
                self.p1,
                self.p2
            )));
        }
        Ok(())
    }

    /// Columns whose match stays inside the right image at every disparity of
    /// the range, the ones `cv2.StereoSGBM` reports too.
    pub fn testable_columns(&self, width: usize) -> std::ops::Range<usize> {
        let first = i64::from(self.max_disparity).max(0);
        let end = width as i64 + i64::from(self.min_disparity).min(0);
        first as usize..end.max(first) as usize
    }

    /// How many disparities are tried. `None` for an empty range, or one that
    /// is too long to count.
    pub fn num_disparities(&self) -> Option<u32> {
        let count = i64::from(self.max_disparity) - i64::from(self.min_disparity) + 1;
        u32::try_from(count).ok().filter(|&count| count > 0)
    }

    /// The penalty for a large change of disparity, by the difference in
    /// brightness between two neighbours. Needs valid penalties.
    pub fn jumps(&self) -> [i16; 256] {
        std::array::from_fn(|step| {
            let lowered = self.p2 * Self::EDGE / (Self::EDGE + step as u32);
            lowered.max(self.p1) as i16
        })
    }

    /// Percent of the second-best cost that the best one must stay below.
    pub fn kept_percent(&self) -> i32 {
        100 - self.uniqueness_ratio.min(99) as i32
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Mog2Params<T: Float> {
    pub width: u32,
    pub height: u32,
    pub n_mixtures: u32,
    pub alpha: T,
    pub var_threshold: T,
    pub background_ratio: T,
    pub var_init: T,
    pub var_min: T,
    pub var_max: T,
    pub adaptive_k: u32,     // 0 = disabled (fixed K), 1 = enabled
    pub max_components: u32, // max K per pixel (default 5, cap at 7)
    pub _padding: [u32; 1],  // Align to 16 bytes for WGSL
}

// SAFETY: `Mog2Params<f32>` is `#[repr(C)]` with every byte occupied — three
// leading `u32`s, six `f32`s, then `adaptive_k`/`max_components`/`_padding` fill the
// 48-byte layout exactly, so there is no padding byte for `Pod` to expose. Only `f32`
// is ever serialised (see `gpu_kernels::mog2_update`). A blanket impl over `T` would
// be unsound: `Mog2Params<f64>` gains 4 bytes of interior padding after the three
// `u32`s and 4 bytes of trailing padding, and safe callers could then read
// uninitialised memory via `bytemuck::bytes_of`.
unsafe impl bytemuck::Pod for Mog2Params<f32> {}
unsafe impl bytemuck::Zeroable for Mog2Params<f32> {}
const _: () = assert!(std::mem::size_of::<Mog2Params<f32>>() == 48);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorConversion {
    RgbToGray,
    BgrToGray,
    GrayToRgb,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarpType {
    Affine,
    Perspective,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MorphologyType {
    Erode,
    Dilate,
    Open,
    Close,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThresholdType {
    Binary,
    BinaryInv,
    Trunc,
    ToZero,
    ToZeroInv,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BorderMode<T: Float> {
    Constant(T),
    Replicate,
    /// Reflect with the border pixel duplicated: `fedcba|abcdefgh|hgfedcb`.
    /// Index −1 maps to 0 and index `len` maps to `len - 1`. OpenCV's
    /// `BORDER_REFLECT`. For length 5, coordinate −1 folds to 0.
    Reflect,
    /// Reflect without duplicating the border pixel: `gfedcb|abcdefgh|gfedcba`.
    /// Index −1 maps to 1 and index `len` maps to `len - 2`.
    ///
    /// This is OpenCV's `BORDER_REFLECT_101` and its default border mode.
    Reflect101,
    Wrap,
}

impl<T: Float> BorderMode<T> {
    /// The same mode with its constant as `f32`, for shaders.
    pub(crate) fn to_f32(self) -> BorderMode<f32> {
        match self {
            Self::Constant(v) => BorderMode::Constant(v.to_f32()),
            Self::Replicate => BorderMode::Replicate,
            Self::Reflect => BorderMode::Reflect,
            Self::Reflect101 => BorderMode::Reflect101,
            Self::Wrap => BorderMode::Wrap,
        }
    }

    /// Number of the mode in the shaders, and the value outside the image.
    pub(crate) fn shader_parameters(self) -> (u32, f32) {
        match self {
            Self::Constant(v) => (0, v.to_f32()),
            Self::Replicate => (1, 0.0),
            Self::Reflect => (2, 0.0),
            Self::Wrap => (3, 0.0),
            Self::Reflect101 => (4, 0.0),
        }
    }
}

/// Non-linear diffusion types for AKAZE scale-space construction
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiffusivityType {
    /// Perona-Malik type 1: g(x) = exp(-x²/k²)
    PeronaMalik1,
    /// Perona-Malik type 2: g(x) = 1 / (1 + x²/k²)
    PeronaMalik2,
    /// Weickert diffusion: g(x) = 1 - exp(-3.315 / (x²/k²)²) for x > 0
    Weickert,
    /// Charbonnier diffusion: g(x) = 1 / sqrt(1 + x²/k²)
    Charbonnier,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemplateMatchMethod {
    SqDiff,
    SqDiffNormed,
    Ccorr,
    CcorrNormed,
    Ccoeff,
    CcoeffNormed,
}

/// `InvalidInput` unless `shape` has exactly one channel.
///
/// For operations that are single-channel by definition, or whose OpenCV
/// counterpart requires one channel (or combines the channels in a way other
/// than one plane at a time, which is not implemented): every backend checks
/// this first, so a colour image gets the same error everywhere instead of
/// having its first plane processed under the input's channel count.
pub(crate) fn require_single_channel(op: &str, shape: &cv_core::TensorShape) -> Result<()> {
    if shape.channels == 1 {
        Ok(())
    } else {
        Err(crate::Error::InvalidInput(format!(
            "{op} expects a single-channel image, got {} channels ({shape:?})",
            shape.channels
        )))
    }
}

/// `mog2_update`'s parameters against its frame and buffers, the same on
/// every backend. `Ok(false)` means there is nothing to update (an empty
/// frame); `Ok(true)` that the update may index `frame`, `model` and `mask`
/// as `params` lays them out.
///
/// `cv::BackgroundSubtractorMOG2` takes the frame size from the frame; here
/// the caller passes it in `params` (the GPU kernel reads it from there), so
/// it must be the frame's: a zero or mismatched width used to panic on the
/// CPU (`chunk_size must not be zero`, or an out-of-range index) and to read
/// and write the GPU buffers out of bounds. The model needs a mixture per
/// pixel (`n_mixtures`, or `max_components` in adaptive mode) and room for
/// `width * height` pixel blocks; the frame one channel, as the model holds
/// one mean per mixture.
pub(crate) fn validate_mog2<T: Float>(
    frame: &cv_core::TensorShape,
    model_len: usize,
    mask_len: usize,
    params: &Mog2Params<T>,
) -> Result<bool> {
    let adaptive = params.adaptive_k != 0;
    let stride = if adaptive {
        if params.max_components == 0 {
            return Err(crate::Error::InvalidInput(
                "mog2_update: adaptive mode needs max_components >= 1".into(),
            ));
        }
        params.max_components as usize * 3 + 1
    } else {
        if params.n_mixtures == 0 {
            return Err(crate::Error::InvalidInput(
                "mog2_update: n_mixtures must be at least 1".into(),
            ));
        }
        params.n_mixtures as usize * 3
    };
    if frame.len() == 0 {
        return Ok(false);
    }
    require_single_channel("mog2_update", frame)?;
    let (h, w) = frame.hw();
    if params.width as usize != w || params.height as usize != h {
        return Err(crate::Error::InvalidInput(format!(
            "mog2_update: params are for a {}x{} frame, the frame is {w}x{h}",
            params.width, params.height
        )));
    }
    let pixels = w * h;
    let need = pixels
        .checked_mul(stride)
        .ok_or_else(|| crate::Error::InvalidInput("mog2_update: model size overflows".into()))?;
    if model_len < need {
        return Err(crate::Error::InvalidInput(format!(
            "mog2_update: the model has {model_len} values, {w}x{h} pixels of {stride} need {need}"
        )));
    }
    if mask_len < pixels {
        return Err(crate::Error::InvalidInput(format!(
            "mog2_update: the mask has {mask_len} values for {pixels} pixels"
        )));
    }
    Ok(true)
}
