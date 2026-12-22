impl ComputeContext for CpuBackend {
    fn backend_type(&self) -> BackendType {
        BackendType::Cpu
    }

    fn device_id(&self) -> DeviceId {
        self.device_id
    }

    fn wait_idle(&self) -> Result<()> {
        Ok(())
    }

    fn last_submission_index(&self) -> crate::SubmissionIndex {
        crate::SubmissionIndex(0)
    }

    #[allow(clippy::needless_range_loop)]
    fn convolve_2d<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        kernel: &Tensor<T, S>,
        border_mode: BorderMode<T>,
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let k_data = kernel
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Kernel not on CPU".into()))?;

        let (h, w) = input.shape.hw();
        let (kh, kw) = kernel.shape.hw();

        // `cv::filter2D` rejects an empty kernel (`!_kernel.empty()`): with
        // no taps there is no filter. An empty image filters to an empty
        // image of its shape.
        if kernel.shape.len() == 0 {
            return Err(crate::Error::InvalidInput(format!(
                "convolve_2d: the kernel {:?} is empty",
                kernel.shape
            )));
        }
        if input.shape.len() == 0 {
            return zeros_tensor(input.shape, input.dtype);
        }

        let mut output_storage =
            S::new(input.shape.len(), T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        // CHW: each channel plane is convolved on its own. Rows were indexed
        // across all `c * h` of them while the border was mapped against `h`,
        // so every row of planes 1.. was folded back into plane 0: a 1x1
        // identity kernel on a 3-plane 2x2 image returned plane 0's rows in
        // planes 1 and 2.
        dst.par_chunks_mut(w)
            .enumerate()
            .for_each(|(row_idx, row)| {
                let (plane, y) = (row_idx / h, row_idx % h);
                let src = &src[plane * h * w..(plane + 1) * h * w];
                for x in 0..w {
                    let mut sum = T::ZERO;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let src_y = y as isize + ky as isize - (kh / 2) as isize;
                            let src_x = x as isize + kx as isize - (kw / 2) as isize;
                            let val =
                                match border::map_border_coord(src_x, src_y, w, h, &border_mode) {
                                    Some((ix, iy)) => src[iy * w + ix],
                                    None => match border_mode {
                                        BorderMode::Constant(v) => v,
                                        _ => T::ZERO,
                                    },
                                };
                            sum += val * k_data[ky * kw + kx];
                        }
                    }
                    row[x] = sum;
                }
            });

        Ok(Tensor {
            storage: output_storage,
            shape: input.shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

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
    ) -> Result<(Tensor<T, S>, Tensor<T, S>)> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();

        let mut gx_storage =
            S::new(input.shape.len(), T::ZERO).map_err(crate::Error::MemoryError)?;
        let mut gy_storage =
            S::new(input.shape.len(), T::ZERO).map_err(crate::Error::MemoryError)?;
        let gx_slice = gx_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Gx output not on CPU".into()))?;
        let gy_slice = gy_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Gy output not on CPU".into()))?;

        // Sobel is separable:
        // Gx = [1 2 1]^T * [-1 0 1]
        // Gy = [-1 0 1]^T * [1 2 1]
        let (kx_deriv, kx_smooth) = match ksize {
            3 => (
                vec![T::from_f32(-1.0), T::ZERO, T::ONE],
                vec![T::ONE, T::from_f32(2.0), T::ONE],
            ),
            5 => (
                vec![
                    T::from_f32(-1.0),
                    T::from_f32(-2.0),
                    T::ZERO,
                    T::from_f32(2.0),
                    T::ONE,
                ],
                vec![
                    T::ONE,
                    T::from_f32(4.0),
                    T::from_f32(6.0),
                    T::from_f32(4.0),
                    T::ONE,
                ],
            ),
            _ => {
                return Err(crate::Error::NotSupported(format!(
                    "Sobel ksize={} not supported on CPU",
                    ksize
                )))
            }
        };

        // An empty image has empty gradients.
        if input.shape.len() == 0 {
            return Ok((
                zeros_tensor(input.shape, input.dtype)?,
                zeros_tensor(input.shape, input.dtype)?,
            ));
        }

        // Each CHW plane is filtered on its own, as `cv::Sobel` filters each
        // channel. The whole `c * h * w` buffer used to go through one
        // `h x w` pass: plane 0 was right, and every row of the other planes
        // was a copy of plane 0's last (row-clamped) gradient row.
        let plane = h * w;
        for (k, (gx_plane, gy_plane)) in gx_slice
            .chunks_mut(plane)
            .zip(gy_slice.chunks_mut(plane))
            .enumerate()
        {
            let src = &src[k * plane..(k + 1) * plane];
            if dx > 0 {
                self.convolve_separable(src, gx_plane, w, h, &kx_deriv, &kx_smooth, border)?;
            }
            if dy > 0 {
                self.convolve_separable(src, gy_plane, w, h, &kx_smooth, &kx_deriv, border)?;
            }
        }

        Ok((
            Tensor {
                storage: gx_storage,
                shape: input.shape,
                dtype: input.dtype,
                _phantom: std::marker::PhantomData,
            },
            Tensor {
                storage: gy_storage,
                shape: input.shape,
                dtype: input.dtype,
                _phantom: std::marker::PhantomData,
            },
        ))
    }

    fn canny<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        low_threshold: T,
        high_threshold: T,
    ) -> Result<Tensor<T, S>> {
        // `cv::Canny` on an 8-bit image (see `cpu::canny_opencv`): the input is
        // rounded and saturated to 0..=255. No pre-blur, 3x3 Sobel, L1
        // magnitude. The GPU backend runs the same integer algorithm.
        let (h, w) = input.shape.hw();
        if input.shape.channels != 1 {
            return Err(crate::Error::InvalidInput(
                "Canny requires a single-channel image".into(),
            ));
        }
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let px: Vec<u8> = src
            .iter()
            .map(|v| crate::cpu::canny_opencv::quantize_u8(Float::to_f32(*v)))
            .collect();
        let mask = crate::cpu::canny_opencv::canny_u8(
            &px,
            w,
            h,
            low_threshold.to_f32() as f64,
            high_threshold.to_f32() as f64,
            false,
        );

        let len = h * w;
        let mut output_storage = S::new(len, T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;
        for (d, &m) in dst.iter_mut().zip(&mask) {
            *d = T::from_f32(m as f32);
        }

        Ok(Tensor {
            storage: output_storage,
            shape: TensorShape::new(1, h, w),
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn hough_lines<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        rho: T,
        theta: T,
        threshold: u32,
    ) -> Result<Vec<cv_core::HoughLine>> {
        // `cv::HoughLines` takes a single-channel edge map (`CV_8UC1`).
        crate::context::require_single_channel("hough_lines", &input.shape)?;
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        // No pixels, no votes. A plane with no channels has none either,
        // although its height and width are not zero.
        if input.shape.len() == 0 {
            return Ok(Vec::new());
        }

        // Layout, binning and peak rule live in `cpu::hough_standard` so the GPU
        // backend reports exactly the same lines.
        let layout =
            crate::cpu::hough_standard::HoughLayout::new(w, h, rho.to_f32(), theta.to_f32());
        let (num_rho, num_theta) = (layout.num_rho, layout.num_theta);

        // Check for overflow in accumulator size
        let acc_size = num_rho
            .checked_mul(num_theta)
            .ok_or_else(|| crate::Error::InvalidInput("Hough accumulator size too large".into()))?;

        let (cos_table, sin_table) = layout.trig_tables();

        // Accumulate votes. One accumulator per rayon *task*, not per image
        // row: a per-row `vec![0; acc_size]` held h accumulators at once -
        // at 1920x1080 with rho = 1, theta = 1 deg that is 793k bins x 4 B x
        // 1080 rows, ~3.4 GB - and then summed them all serially.
        let accumulator = (0..h)
            .into_par_iter()
            .fold(
                || vec![0u32; acc_size],
                |mut acc, y| {
                    for x in 0..w {
                        if src[y * w + x] > T::ZERO {
                            for t in 0..num_theta {
                                let k = layout.bin(x, y, cos_table[t], sin_table[t]);
                                if let Some(i) = layout.index(t, k) {
                                    acc[i] += 1;
                                }
                            }
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![0u32; acc_size],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(&b) {
                        *x += y;
                    }
                    a
                },
            );

        // OpenCV's `findLocalMaximums`, strongest first (see `cpu::hough_standard`).
        // Without the local-maximum test a single 64-px segment came back as
        // three lines (theta 1.553/1.571/1.588, votes 58/64/57).
        Ok(layout.peaks(&accumulator, threshold))
    }

    fn hough_circles<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        min_radius: T,
        max_radius: T,
        threshold: u32,
    ) -> Result<Vec<cv_core::HoughCircle>> {
        // `cv::HoughCircles` takes a single-channel image (`CV_8UC1`).
        crate::context::require_single_channel("hough_circles", &input.shape)?;
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();

        let min_r = min_radius.to_f32().max(1.0) as usize;
        let max_r = max_radius.to_f32() as usize;
        if min_r >= max_r {
            return Err(crate::Error::InvalidInput(
                "hough_circles: min_radius must be less than max_radius".into(),
            ));
        }
        // No pixels, no circles; `h - 1` below would also underflow.
        if input.shape.len() == 0 {
            return Ok(Vec::new());
        }

        // Step 1: Compute gradients for direction voting
        // We need Sobel, which requires bytemuck::Pod + Debug. Since we're in a generic
        // context, compute simple central differences directly.
        let mut gx = vec![0.0f32; h * w];
        let mut gy = vec![0.0f32; h * w];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                gx[y * w + x] = src[y * w + x + 1].to_f32() - src[y * w + x - 1].to_f32();
                gy[y * w + x] = src[(y + 1) * w + x].to_f32() - src[(y - 1) * w + x].to_f32();
            }
        }

        // Step 2: Accumulate center votes along gradient direction
        let mut center_acc = vec![0u32; h * w];

        // Collect edge pixels
        let edge_pixels: Vec<(usize, usize)> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .filter(|&(x, y)| src[y * w + x] > T::ZERO)
            .collect();

        for &(x, y) in &edge_pixels {
            let dx = gx[y * w + x];
            let dy = gy[y * w + x];
            let mag = (dx * dx + dy * dy).sqrt();
            if mag < 1e-6 {
                continue;
            }
            let nx = dx / mag;
            let ny = dy / mag;

            // Vote along positive and negative gradient direction
            for sign in &[1.0f32, -1.0f32] {
                for r in min_r..=max_r {
                    let cx = (x as f32 + sign * nx * r as f32).round() as i32;
                    let cy = (y as f32 + sign * ny * r as f32).round() as i32;
                    if cx >= 0 && cx < w as i32 && cy >= 0 && cy < h as i32 {
                        center_acc[cy as usize * w + cx as usize] += 1;
                    }
                }
            }
        }

        // Step 3: Find candidate centers above a center threshold
        // Use threshold/2 for centers (since final threshold applies to radius accumulation)
        let center_thresh = (threshold / 2).max(1);
        let mut candidates: Vec<(usize, usize, u32)> = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let votes = center_acc[y * w + x];
                if votes >= center_thresh {
                    // Simple 3x3 NMS for centers
                    let mut is_max = true;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let ny = y as i32 + dy;
                            let nx = x as i32 + dx;
                            if ny >= 0
                                && ny < h as i32
                                && nx >= 0
                                && nx < w as i32
                                && center_acc[ny as usize * w + nx as usize] > votes
                            {
                                is_max = false;
                                break;
                            }
                        }
                        if !is_max {
                            break;
                        }
                    }
                    if is_max {
                        candidates.push((x, y, votes));
                    }
                }
            }
        }

        // Step 4: For each candidate center, accumulate radius votes
        let num_radii = max_r - min_r + 1;
        let circles: Vec<cv_core::HoughCircle> = candidates
            .par_iter()
            .filter_map(|&(cx, cy, _)| {
                let mut radius_acc = vec![0u32; num_radii];

                for &(ex, ey) in &edge_pixels {
                    let dx = ex as f32 - cx as f32;
                    let dy = ey as f32 - cy as f32;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let r_idx = dist.round() as usize;
                    if r_idx >= min_r && r_idx <= max_r {
                        radius_acc[r_idx - min_r] += 1;
                    }
                }

                // Find best radius
                let mut best_votes = 0u32;
                let mut best_r = 0usize;
                for (i, &v) in radius_acc.iter().enumerate() {
                    if v > best_votes {
                        best_votes = v;
                        best_r = i + min_r;
                    }
                }

                if best_votes >= threshold {
                    Some(cv_core::HoughCircle {
                        cx: cx as f32,
                        cy: cy as f32,
                        r: best_r as f32,
                        score: best_votes,
                    })
                } else {
                    None
                }
            })
            .collect();

        Ok(circles)
    }

    fn match_template<
        T: Float + 'static,
        S: Storage<T> + 'static,
        OS: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        image: &Tensor<T, S>,
        template: &Tensor<T, S>,
        method: TemplateMatchMethod,
    ) -> Result<Tensor<T, OS>> {
        let img = image
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Image not on CPU".into()))?;
        let tmpl = template
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Template not on CPU".into()))?;

        let (img_h, img_w) = image.shape.hw();
        let (tmpl_h, tmpl_w) = template.shape.hw();

        // `cv::matchTemplate` rejects an empty image or template: no window
        // can be scored against nothing.
        if image.shape.len() == 0 || template.shape.len() == 0 {
            return Err(crate::Error::InvalidInput(format!(
                "match_template: empty image {:?} or template {:?}",
                image.shape, template.shape
            )));
        }
        // `cv::matchTemplate` requires the template's type, channel count
        // included, to be the image's.
        if image.shape.channels != template.shape.channels {
            return Err(crate::Error::InvalidInput(format!(
                "match_template: the image has {} channels, the template {}",
                image.shape.channels, template.shape.channels
            )));
        }
        if tmpl_h > img_h || tmpl_w > img_w {
            return Err(crate::Error::InvalidInput(
                "Template larger than image".into(),
            ));
        }

        let out_h = img_h - tmpl_h + 1;
        let out_w = img_w - tmpl_w + 1;

        let mut output_storage =
            OS::new(out_h * out_w, T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        // f64 accumulation, one pass per window, integral images for the
        // window sums, every term summed over the channels (see
        // `cpu::template_match`).
        let img64: Vec<f64> = img.iter().map(|v| Float::to_f64(*v)).collect();
        let tmpl64: Vec<f64> = tmpl.iter().map(|v| Float::to_f64(*v)).collect();
        let scores = crate::cpu::template_match::match_template_f64(
            &img64,
            img_w,
            img_h,
            &tmpl64,
            tmpl_w,
            tmpl_h,
            image.shape.channels,
            method,
        );
        dst.par_iter_mut()
            .zip(scores.par_iter())
            .for_each(|(d, &v)| *d = T::from_f64(v));

        Ok(Tensor {
            storage: output_storage,
            shape: TensorShape::new(1, out_h, out_w),
            dtype: image.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn detect_objects<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        threshold: T,
    ) -> Result<Vec<cv_core::Detection>> {
        // The cascade scores a gray image.
        crate::context::require_single_channel("detect_objects", &input.shape)?;
        // Sliding-window cascade classifier using an integral image approach.
        // The input tensor is expected to be a single-channel image (1, H, W).
        let data = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        if h < 24 || w < 24 || input.shape.len() == 0 {
            return Ok(Vec::new());
        }

        // Build integral image for fast rectangle-sum queries.
        let mut integral = vec![0.0f64; (h + 1) * (w + 1)];
        for y in 0..h {
            let mut row_sum = 0.0f64;
            for x in 0..w {
                row_sum += data[y * w + x].to_f64();
                integral[(y + 1) * (w + 1) + (x + 1)] = integral[y * (w + 1) + (x + 1)] + row_sum;
            }
        }

        // Helper: sum of pixels in rectangle [y0, y1) x [x0, x1) using the integral image.
        let rect_sum = |y0: usize, x0: usize, y1: usize, x1: usize| -> f64 {
            let iw = w + 1;
            integral[y1 * iw + x1] - integral[y0 * iw + x1] - integral[y1 * iw + x0]
                + integral[y0 * iw + x0]
        };

        // Simple Haar-like feature evaluation at multiple scales.
        // We use a two-rectangle horizontal feature (left half dark, right half bright)
        // as a basic edge detector, common in face/object detection cascades.
        let base_win = 24usize;
        let mut detections = Vec::new();
        let threshold_f64 = threshold.to_f64();

        let mut scale = 1.0f64;
        while (scale * base_win as f64) as usize <= h.min(w) {
            let win = (scale * base_win as f64) as usize;
            let step = (scale * 2.0).max(1.0) as usize;
            let half_w = win / 2;

            let area = (win * win) as f64;
            let half_area = (win * half_w) as f64;

            for y in (0..=h.saturating_sub(win)).step_by(step) {
                for x in (0..=w.saturating_sub(win)).step_by(step) {
                    // Evaluate a set of simple Haar-like features.
                    let total = rect_sum(y, x, y + win, x + win);
                    let mean = total / area;

                    // Feature 1: vertical edge (left vs right halves)
                    let left = rect_sum(y, x, y + win, x + half_w);
                    let right = rect_sum(y, x + half_w, y + win, x + win);
                    let f1 = ((left - right) / half_area).abs();

                    // Feature 2: horizontal edge (top vs bottom halves)
                    let half_h = win / 2;
                    let top = rect_sum(y, x, y + half_h, x + win);
                    let bottom = rect_sum(y + half_h, x, y + win, x + win);
                    let f2 = ((top - bottom) / half_area).abs();

                    // Feature 3: center-surround (center quarter vs rest)
                    let qx = win / 4;
                    let qy = win / 4;
                    let center = rect_sum(y + qy, x + qx, y + qy + half_h, x + qx + half_w);
                    let center_area = (half_h * half_w) as f64;
                    let surround = (total - center) / (area - center_area);
                    let f3 = ((center / center_area) - surround).abs();

                    // Combine features into a simple score.
                    // Normalize by the mean intensity to be somewhat contrast-invariant.
                    let norm = mean.max(1e-6);
                    let score = (f1 + f2 + f3) / (3.0 * norm);

                    if score > threshold_f64 {
                        detections.push(cv_core::Detection {
                            rect: cv_core::Rect::new(x as f32, y as f32, win as f32, win as f32),
                            score: score as f32,
                            class_id: 0,
                        });
                    }
                }
            }
            scale *= 1.2;
        }

        // Simple greedy NMS to remove overlapping detections.
        detections.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut keep = Vec::new();
        let mut suppressed = vec![false; detections.len()];
        for i in 0..detections.len() {
            if suppressed[i] {
                continue;
            }
            keep.push(detections[i]);
            let ri = &detections[i].rect;
            for j in (i + 1)..detections.len() {
                if suppressed[j] {
                    continue;
                }
                let rj = &detections[j].rect;
                // Compute IoU.
                let x1 = ri.x.max(rj.x);
                let y1 = ri.y.max(rj.y);
                let x2 = (ri.x + ri.w).min(rj.x + rj.w);
                let y2 = (ri.y + ri.h).min(rj.y + rj.h);
                let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
                let union = ri.w * ri.h + rj.w * rj.h - inter;
                if union > 0.0 && inter / union > 0.4 {
                    suppressed[j] = true;
                }
            }
        }

        Ok(keep)
    }

    #[allow(clippy::needless_range_loop)]
    fn stereo_match<
        T: Float + 'static,
        S: Storage<T> + 'static,
        OS: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        left: &Tensor<T, S>,
        right: &Tensor<T, S>,
        params: &StereoMatchParams,
    ) -> Result<Tensor<T, OS>> {
        params.require_block_matching()?;
        let left_data = left
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Left image not on CPU".into()))?;
        let right_data = right
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Right image not on CPU".into()))?;

        if left.shape.channels != 1 || right.shape.channels != 1 {
            return Err(crate::Error::InvalidInput(
                "stereo_match expects single-channel (grayscale) images".into(),
            ));
        }
        let (h, w) = left.shape.hw();
        let (rh, rw) = right.shape.hw();
        if h != rh || w != rw {
            return Err(crate::Error::InvalidInput(
                "Left and right images must have the same dimensions".into(),
            ));
        }
        // An empty pair has an empty disparity map.
        if h * w == 0 {
            return zeros_tensor(TensorShape::new(1, h, w), left.dtype);
        }

        let block_size = params.block_size;
        let half_block = block_size / 2;
        let min_disp = params.min_disparity;
        let num_disp = params.num_disparities;

        // Border pixels are "no match", and the sentinel says so explicitly.
        //
        // The buffer was previously initialised to `T::ZERO`, so a border pixel
        // read back as disparity 0.0 - which is a *valid* disparity for any
        // matcher whose range includes 0. The GPU shader writes -1.0 for the same
        // pixels (`crates/hal/shaders/stereo_match.wgsl` line ~47), so the two
        // backends disagreed: measured, CPU `[0,0,0,...]` against GPU
        // `[-1,-1,-1,...]` around the border ring.
        //
        // `disparity_to_depth` happens to filter `d < 0.5`, which catches both, so
        // nothing downstream was corrupted - but a caller reading the raw map
        // cannot tell a border pixel from a genuine zero-disparity match, and the
        // two backends returning different values for the same input is exactly
        // the divergence the parity suite exists to catch. That suite only found
        // it once the probe actually asserted instead of printing.
        const NO_MATCH: f32 = -1.0;
        let mut output_storage =
            OS::new(h * w, T::from_f32(NO_MATCH)).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        // Integer-valued images (the usual u8-derived input): per-disparity
        // running box sums, O(W*H*D) instead of O(W*H*D*B^2). Every partial
        // sum is an exact integer in `T` under `integer_pixels`' bound, so the
        // costs, comparisons and chosen disparities equal the dense loop's.
        if block_size >= 1
            && let Some((li, ri)) =
                crate::cpu::stereo_sad::integer_pixels(left_data, right_data, block_size)
            {
                let best = crate::cpu::stereo_sad::block_match_sad(
                    &li, &ri, w, h, block_size, min_disp, num_disp,
                );
                for (o, b) in dst.iter_mut().zip(&best) {
                    if let Some(d) = b {
                        *o = T::from_f32(*d as f32);
                    }
                }
                return Ok(Tensor {
                    storage: output_storage,
                    shape: TensorShape::new(1, h, w),
                    dtype: left.dtype,
                    _phantom: std::marker::PhantomData,
                });
            }

        // Block matching with SAD (Sum of Absolute Differences)
        dst.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
            if y < half_block || y + half_block >= h {
                return;
            }
            for x in 0..w {
                if x < half_block || x + half_block >= w {
                    continue;
                }

                // NO_MATCH unless some disparity could actually be tested.
                // Starting from 0 reported disparity 0 - a valid value - for
                // pixels where every candidate fell outside the right image
                // (e.g. `min_disparity = 8` near the left edge).
                let mut best_sad = T::from_f32(f32::MAX);
                let mut best_disp = T::from_f32(NO_MATCH);

                for d in 0..num_disp {
                    let disp = min_disp + d;
                    let rx = x as i32 - disp;
                    if rx < half_block as i32 || rx + half_block as i32 >= w as i32 {
                        continue;
                    }
                    let rx = rx as usize;

                    let mut sad = T::ZERO;
                    for by in 0..block_size {
                        let sy = y - half_block + by;
                        for bx in 0..block_size {
                            let lx = x - half_block + bx;
                            let rrx = rx - half_block + bx;
                            let lv = left_data[sy * w + lx];
                            let rv = right_data[sy * w + rrx];
                            sad += (lv - rv).abs();
                        }
                    }

                    if sad < best_sad {
                        best_sad = sad;
                        best_disp = T::from_f32(disp as f32);
                    }
                }

                row_out[x] = best_disp;
            }
        });

        Ok(Tensor {
            storage: output_storage,
            shape: TensorShape::new(1, h, w),
            dtype: left.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn triangulate_points<
        T: Float + 'static,
        S: Storage<T> + 'static,
        OS: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        proj_left: &[[T; 4]; 3],
        proj_right: &[[T; 4]; 3],
        points_left: &Tensor<T, S>,
        points_right: &Tensor<T, S>,
    ) -> Result<Tensor<T, OS>> {
        // DLT triangulation: given projection matrices P1, P2 and corresponding
        // 2D point pairs, compute 3D points via SVD of the linear system.
        //
        // Input tensors: (1, N, 2) — N points, each with (x, y) coordinates.
        // Output tensor: (1, N, 3) — N 3D points (x, y, z).
        let left_data = points_left
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Left points not on CPU".into()))?;
        let right_data = points_right
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Right points not on CPU".into()))?;

        // Determine number of points. The tensor is (1, N, 2), so total elements = N*2.
        let n = left_data.len() / 2;
        if n == 0 || right_data.len() / 2 != n {
            return Err(crate::Error::InvalidInput(
                "Left and right point counts must match and be > 0".into(),
            ));
        }

        // Convert projection matrices to f64 for numerical stability.
        let p1: [[f64; 4]; 3] = [
            [
                proj_left[0][0].to_f64(),
                proj_left[0][1].to_f64(),
                proj_left[0][2].to_f64(),
                proj_left[0][3].to_f64(),
            ],
            [
                proj_left[1][0].to_f64(),
                proj_left[1][1].to_f64(),
                proj_left[1][2].to_f64(),
                proj_left[1][3].to_f64(),
            ],
            [
                proj_left[2][0].to_f64(),
                proj_left[2][1].to_f64(),
                proj_left[2][2].to_f64(),
                proj_left[2][3].to_f64(),
            ],
        ];
        let p2: [[f64; 4]; 3] = [
            [
                proj_right[0][0].to_f64(),
                proj_right[0][1].to_f64(),
                proj_right[0][2].to_f64(),
                proj_right[0][3].to_f64(),
            ],
            [
                proj_right[1][0].to_f64(),
                proj_right[1][1].to_f64(),
                proj_right[1][2].to_f64(),
                proj_right[1][3].to_f64(),
            ],
            [
                proj_right[2][0].to_f64(),
                proj_right[2][1].to_f64(),
                proj_right[2][2].to_f64(),
                proj_right[2][3].to_f64(),
            ],
        ];

        let mut output = vec![T::ZERO; n * 3];

        for i in 0..n {
            let x1 = left_data[i * 2].to_f64();
            let y1 = left_data[i * 2 + 1].to_f64();
            let x2 = right_data[i * 2].to_f64();
            let y2 = right_data[i * 2 + 1].to_f64();

            // Build the 4x4 DLT matrix A:
            //   row 0: x1 * P1[2,:] - P1[0,:]
            //   row 1: y1 * P1[2,:] - P1[1,:]
            //   row 2: x2 * P2[2,:] - P2[0,:]
            //   row 3: y2 * P2[2,:] - P2[1,:]
            let a: [[f64; 4]; 4] = [
                [
                    x1 * p1[2][0] - p1[0][0],
                    x1 * p1[2][1] - p1[0][1],
                    x1 * p1[2][2] - p1[0][2],
                    x1 * p1[2][3] - p1[0][3],
                ],
                [
                    y1 * p1[2][0] - p1[1][0],
                    y1 * p1[2][1] - p1[1][1],
                    y1 * p1[2][2] - p1[1][2],
                    y1 * p1[2][3] - p1[1][3],
                ],
                [
                    x2 * p2[2][0] - p2[0][0],
                    x2 * p2[2][1] - p2[0][1],
                    x2 * p2[2][2] - p2[0][2],
                    x2 * p2[2][3] - p2[0][3],
                ],
                [
                    y2 * p2[2][0] - p2[1][0],
                    y2 * p2[2][1] - p2[1][1],
                    y2 * p2[2][2] - p2[1][2],
                    y2 * p2[2][3] - p2[1][3],
                ],
            ];

            // Solve via SVD of A^T A (4x4 symmetric matrix).
            // The solution is the eigenvector corresponding to the smallest eigenvalue.
            // Compute A^T * A.
            let mut ata = [[0.0f64; 4]; 4];
            for r in 0..4 {
                for c in r..4 {
                    let mut s = 0.0f64;
                    for row in &a {
                        s += row[r] * row[c];
                    }
                    ata[r][c] = s;
                    ata[c][r] = s;
                }
            }

            // Use the Jacobi eigenvalue algorithm for the 4x4 symmetric matrix A^T A.
            // We need the eigenvector corresponding to the smallest eigenvalue.
            let mut v = [[0.0f64; 4]; 4];
            for (j, row) in v.iter_mut().enumerate() {
                row[j] = 1.0;
            }
            let mut d = ata;

            for _ in 0..100 {
                // Find the largest off-diagonal element.
                let mut max_val = 0.0f64;
                let mut p_idx = 0;
                let mut q_idx = 1;
                #[allow(clippy::needless_range_loop)]
                for r in 0..4 {
                    for c in (r + 1)..4 {
                        let val = d[r][c].abs();
                        if val > max_val {
                            max_val = val;
                            p_idx = r;
                            q_idx = c;
                        }
                    }
                }
                if max_val < 1e-15 {
                    break;
                }

                // Compute Jacobi rotation.
                let app = d[p_idx][p_idx];
                let aqq = d[q_idx][q_idx];
                let apq = d[p_idx][q_idx];

                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                // Update D = G^T D G.
                let mut new_d = d;
                new_d[p_idx][p_idx] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                new_d[q_idx][q_idx] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                new_d[p_idx][q_idx] = 0.0;
                new_d[q_idx][p_idx] = 0.0;

                for j in 0..4 {
                    if j == p_idx || j == q_idx {
                        continue;
                    }
                    let djp = d[j][p_idx];
                    let djq = d[j][q_idx];
                    new_d[j][p_idx] = c * djp - s * djq;
                    new_d[p_idx][j] = new_d[j][p_idx];
                    new_d[j][q_idx] = s * djp + c * djq;
                    new_d[q_idx][j] = new_d[j][q_idx];
                }
                d = new_d;

                // Update eigenvectors V = V * G.
                for row in &mut v {
                    let vjp = row[p_idx];
                    let vjq = row[q_idx];
                    row[p_idx] = c * vjp - s * vjq;
                    row[q_idx] = s * vjp + c * vjq;
                }
            }

            // Find the index of the smallest eigenvalue (diagonal of d).
            let mut min_idx = 0;
            let mut min_ev = d[0][0];
            for (j, d_row) in d.iter().enumerate().skip(1) {
                if d_row[j] < min_ev {
                    min_ev = d_row[j];
                    min_idx = j;
                }
            }

            // The corresponding column of V is the solution in homogeneous coords.
            let w_val = v[3][min_idx];
            if w_val.abs() < 1e-12 {
                // Point at infinity; set to large values.
                output[i * 3] = T::from_f64(v[0][min_idx]);
                output[i * 3 + 1] = T::from_f64(v[1][min_idx]);
                output[i * 3 + 2] = T::from_f64(v[2][min_idx]);
            } else {
                output[i * 3] = T::from_f64(v[0][min_idx] / w_val);
                output[i * 3 + 1] = T::from_f64(v[1][min_idx] / w_val);
                output[i * 3 + 2] = T::from_f64(v[2][min_idx] / w_val);
            }
        }

        let output_storage = OS::from_vec(output).map_err(crate::Error::MemoryError)?;
        Ok(Tensor {
            storage: output_storage,
            shape: TensorShape::new(1, n, 3),
            dtype: points_left.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn find_chessboard_corners<
        T: Float + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        image: &Tensor<T, S>,
        pattern_size: (usize, usize),
    ) -> Result<Vec<cv_core::KeyPoint>> {
        // Corners are found on a gray image (`cv::findChessboardCorners` converts colour).
        crate::context::require_single_channel("find_chessboard_corners", &image.shape)?;
        // Basic chessboard corner finder via Harris corner detection + grid ordering.
        //
        // Algorithm:
        //   1. Compute image gradients (Sobel)
        //   2. Compute Harris corner response
        //   3. Non-maximum suppression to find candidate corners
        //   4. Filter and order candidates into the expected grid pattern

        let src = image
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Image not on CPU".into()))?;
        let (h, w) = image.shape.hw();
        let (pattern_rows, pattern_cols) = pattern_size;
        let expected_corners = pattern_rows * pattern_cols;

        // A plane with no channels is as empty as one with no rows.
        if h < 3 || w < 3 || image.shape.len() == 0 {
            return Err(crate::Error::InvalidInput(
                "Image too small for chessboard detection".into(),
            ));
        }

        // Convert to f32 working buffer
        let img: Vec<f32> = src.iter().map(|v| v.to_f32().unwrap_or(0.0)).collect();

        // Compute Sobel gradients Ix, Iy
        let mut ix = vec![0.0f32; h * w];
        let mut iy = vec![0.0f32; h * w];
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let idx = |dy: isize, dx: isize| -> f32 {
                    img[(y as isize + dy) as usize * w + (x as isize + dx) as usize]
                };
                ix[y * w + x] = -idx(-1, -1) + idx(-1, 1) - 2.0 * idx(0, -1) + 2.0 * idx(0, 1)
                    - idx(1, -1)
                    + idx(1, 1);
                iy[y * w + x] = -idx(-1, -1) - 2.0 * idx(-1, 0) - idx(-1, 1)
                    + idx(1, -1)
                    + 2.0 * idx(1, 0)
                    + idx(1, 1);
            }
        }

        // Compute Harris response: det(M) - k * trace(M)^2
        // where M = [[sum(Ix^2), sum(Ix*Iy)], [sum(Ix*Iy), sum(Iy^2)]]
        let k_harris = 0.04f32;
        let win = 3i32; // half-window for summation
        let mut response = vec![0.0f32; h * w];

        for y in (win as usize)..(h - win as usize) {
            for x in (win as usize)..(w - win as usize) {
                let mut sxx = 0.0f32;
                let mut syy = 0.0f32;
                let mut sxy = 0.0f32;
                for dy in -win..=win {
                    for dx in -win..=win {
                        let idx = (y as i32 + dy) as usize * w + (x as i32 + dx) as usize;
                        let gx = ix[idx];
                        let gy = iy[idx];
                        sxx += gx * gx;
                        syy += gy * gy;
                        sxy += gx * gy;
                    }
                }
                let det = sxx * syy - sxy * sxy;
                let trace = sxx + syy;
                response[y * w + x] = det - k_harris * trace * trace;
            }
        }

        // Find threshold: use a fraction of the max response
        let max_response = response.iter().cloned().fold(0.0f32, f32::max);
        if max_response <= 0.0 {
            return Err(crate::Error::RuntimeError(
                "No corners detected in image — chessboard pattern not found".into(),
            ));
        }
        let threshold = max_response * 0.01;

        // Non-maximum suppression with a radius
        let nms_radius = 5usize;
        let mut candidates: Vec<(f32, f32, f32)> = Vec::new(); // (x, y, response)
        for y in nms_radius..(h - nms_radius) {
            for x in nms_radius..(w - nms_radius) {
                let r = response[y * w + x];
                if r < threshold {
                    continue;
                }
                let mut is_max = true;
                'outer: for dy in -(nms_radius as i32)..=(nms_radius as i32) {
                    for dx in -(nms_radius as i32)..=(nms_radius as i32) {
                        if dy == 0 && dx == 0 {
                            continue;
                        }
                        let ny = (y as i32 + dy) as usize;
                        let nx = (x as i32 + dx) as usize;
                        if response[ny * w + nx] >= r {
                            is_max = false;
                            break 'outer;
                        }
                    }
                }
                if is_max {
                    candidates.push((x as f32, y as f32, r));
                }
            }
        }

        if candidates.len() < expected_corners {
            return Err(crate::Error::RuntimeError(format!(
                "Found only {} corner candidates, need {} for {}x{} chessboard pattern",
                candidates.len(),
                expected_corners,
                pattern_rows,
                pattern_cols,
            )));
        }

        // Sort by response (strongest first) and take top candidates
        candidates.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        candidates.truncate(expected_corners * 4); // keep generous surplus for grid fitting

        // Order corners into a grid: sort by y first, then by x within each row.
        // Partition candidates into rows based on y-clustering.
        candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        // Simple row clustering: group by y proximity
        let row_tolerance = (h as f32) / (pattern_rows as f32 + 1.0) * 0.5;
        let mut rows: Vec<Vec<(f32, f32, f32)>> = Vec::new();
        for &c in &candidates {
            let mut found = false;
            for row in rows.iter_mut() {
                let row_y = row.iter().map(|r| r.1).sum::<f32>() / row.len() as f32;
                if (c.1 - row_y).abs() < row_tolerance {
                    row.push(c);
                    found = true;
                    break;
                }
            }
            if !found {
                rows.push(vec![c]);
            }
        }

        // Sort rows by average y, then sort each row by x
        rows.sort_by(|a, b| {
            let ay = a.iter().map(|r| r.1).sum::<f32>() / a.len() as f32;
            let by = b.iter().map(|r| r.1).sum::<f32>() / b.len() as f32;
            ay.partial_cmp(&by).unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut ordered: Vec<cv_core::KeyPoint> = Vec::new();
        for row in &mut rows {
            row.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            // Take up to pattern_cols corners per row
            for c in row.iter().take(pattern_cols) {
                if ordered.len() < expected_corners {
                    ordered.push(
                        cv_core::KeyPoint::new(c.0 as f64, c.1 as f64).with_response(c.2 as f64),
                    );
                }
            }
        }

        if ordered.len() < expected_corners {
            return Err(crate::Error::RuntimeError(format!(
                "Could not arrange corners into {}x{} grid (found {} in grid)",
                pattern_rows,
                pattern_cols,
                ordered.len(),
            )));
        }

        ordered.truncate(expected_corners);
        Ok(ordered)
    }

    fn dispatch<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        name: &str,
        _buffers: &[&Tensor<u8, S>],
        _uniforms: &[u8],
        _workgroups: (u32, u32, u32),
    ) -> Result<()> {
        // The CPU backend cannot execute GPU shader source code directly.
        // However, for well-known kernel names we provide guidance on the
        // equivalent dedicated ComputeContext method that should be used
        // instead.  This makes the error actionable rather than opaque.
        let suggestion = match name {
            n if n.contains("threshold") => {
                Some("Use ComputeContext::threshold() for thresholding operations.")
            }
            n if n.contains("convolve") || n.contains("conv2d") || n.contains("convolution") => {
                Some("Use ComputeContext::convolve_2d() for convolution operations.")
            }
            n if n.contains("sobel") => {
                Some("Use ComputeContext::sobel() for Sobel gradient computation.")
            }
            n if n.contains("canny") => {
                Some("Use ComputeContext::canny() for Canny edge detection.")
            }
            n if n.contains("gaussian") || n.contains("blur") => {
                Some("Use ComputeContext::gaussian_blur() for Gaussian blurring.")
            }
            n if n.contains("morph") || n.contains("erode") || n.contains("dilate") => {
                Some("Use ComputeContext::morphology() for morphological operations.")
            }
            n if n.contains("warp") || n.contains("affine") || n.contains("perspective") => {
                Some("Use ComputeContext::warp() for geometric transformations.")
            }
            n if n.contains("nms") || n.contains("non_max") => {
                Some("Use ComputeContext::nms() or nms_boxes() for non-maximum suppression.")
            }
            n if n.contains("hough") => {
                Some("Use ComputeContext::hough_lines() or hough_circles() for Hough transforms.")
            }
            n if n.contains("resize") => Some("Use ComputeContext::resize() for image resizing."),
            n if n.contains("color")
                || n.contains("cvt")
                || n.contains("rgb")
                || n.contains("gray") =>
            {
                Some("Use ComputeContext::cvt_color() for color space conversion.")
            }
            n if n.contains("match_template") || n.contains("template") => {
                Some("Use ComputeContext::match_template() for template matching.")
            }
            n if n.contains("bilateral") => {
                Some("Use ComputeContext::bilateral_filter() for bilateral filtering.")
            }
            n if n.contains("fast") || n.contains("keypoint") => {
                Some("Use ComputeContext::fast_detect() for FAST keypoint detection.")
            }
            n if n.contains("subtract") || n.contains("sub") => {
                Some("Use ComputeContext::subtract() for element-wise subtraction.")
            }
            n if n.contains("sift") => {
                Some("Use ComputeContext::sift_extrema() / compute_sift_descriptors() for SIFT.")
            }
            n if n.contains("icp") => {
                Some("Use ComputeContext::icp_correspondences() / icp_accumulate() for ICP.")
            }
            n if n.contains("stereo") || n.contains("disparity") => {
                Some("Use ComputeContext::stereo_match() for stereo matching.")
            }
            n if n.contains("optical_flow") || n.contains("lk") => {
                Some("Use ComputeContext::optical_flow_lk() for optical flow computation.")
            }
            _ => None,
        };

        let detail = match suggestion {
            Some(hint) => format!("CPU backend cannot execute GPU kernel '{}'. {}", name, hint),
            None => format!(
                "CPU backend cannot execute GPU kernel '{}'. \
                 This kernel has no known CPU equivalent in ComputeContext. \
                 Use a GPU backend (WGPU/CubeCL) for custom compute shaders, \
                 or call the appropriate dedicated ComputeContext method instead.",
                name
            ),
        };

        Err(crate::Error::NotSupported(detail))
    }

    fn threshold<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        thresh: T,
        max_value: T,
        typ: ThresholdType,
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let len = src.len();

        let mut output_storage = S::new(len, T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f32>() && self.simd_available {
            let src_f32: &[f32] = bytemuck::cast_slice(src);
            let dst_f32: &mut [f32] = bytemuck::cast_slice_mut(dst);
            let thresh_f32 = thresh.to_f32();
            let max_f32 = max_value.to_f32();

            let thresh_v = f32x8::splat(thresh_f32);
            let max_v = f32x8::splat(max_f32);
            let zero_v = f32x8::ZERO;

            dst_f32
                .par_chunks_mut(4096)
                .enumerate()
                .for_each(|(chunk_idx, dst_chunk)| {
                    let offset = chunk_idx * 4096;
                    let src_chunk = &src_f32[offset..offset + dst_chunk.len()];

                    let n = dst_chunk.len();
                    for i in (0..n).step_by(8) {
                        if i + 8 <= n {
                            let s_v = f32x8::from_array(src_chunk[i..i + 8].try_into().unwrap());
                            let res = match typ {
                                ThresholdType::Binary => s_v.simd_gt(thresh_v).select(max_v, zero_v),
                                ThresholdType::BinaryInv => {
                                    s_v.simd_gt(thresh_v).select(zero_v, max_v)
                                }
                                // `v > t ? t : v`, as the scalar path and
                                // OpenCV. Not `s_v.min(thresh_v)`: that
                                // returned the threshold for a NaN input
                                // where every other path keeps the NaN,
                                // and broke a -0 / +0 tie by platform
                                // (x86 `minps` gives the threshold,
                                // AArch64 `fminnm` gives -0).
                                ThresholdType::Trunc => s_v.simd_gt(thresh_v).select(thresh_v, s_v),
                                ThresholdType::ToZero => s_v.simd_gt(thresh_v).select(s_v, zero_v),
                                ThresholdType::ToZeroInv => s_v.simd_gt(thresh_v).select(zero_v, s_v),
                            };
                            dst_chunk[i..i + 8].copy_from_slice(&res.to_array());
                        } else {
                            for j in i..n {
                                let value = src_chunk[j];
                                dst_chunk[j] = match typ {
                                    ThresholdType::Binary => {
                                        if value > thresh_f32 {
                                            max_f32
                                        } else {
                                            0.0
                                        }
                                    }
                                    ThresholdType::BinaryInv => {
                                        if value > thresh_f32 {
                                            0.0
                                        } else {
                                            max_f32
                                        }
                                    }
                                    // As the SIMD lanes; not `f32::min`, see
                                    // there.
                                    ThresholdType::Trunc => {
                                        if value > thresh_f32 {
                                            thresh_f32
                                        } else {
                                            value
                                        }
                                    }
                                    ThresholdType::ToZero => {
                                        if value > thresh_f32 {
                                            value
                                        } else {
                                            0.0
                                        }
                                    }
                                    ThresholdType::ToZeroInv => {
                                        if value > thresh_f32 {
                                            0.0
                                        } else {
                                            value
                                        }
                                    }
                                };
                            }
                        }
                    }
                });
        } else {
            // Scalar fallback for other types or when SIMD is disabled
            dst.par_iter_mut().enumerate().for_each(|(i, val)| {
                let value = src[i];
                *val = match typ {
                    ThresholdType::Binary => {
                        if value > thresh {
                            max_value
                        } else {
                            T::ZERO
                        }
                    }
                    ThresholdType::BinaryInv => {
                        if value > thresh {
                            T::ZERO
                        } else {
                            max_value
                        }
                    }
                    ThresholdType::Trunc => {
                        if value > thresh {
                            thresh
                        } else {
                            value
                        }
                    }
                    ThresholdType::ToZero => {
                        if value > thresh {
                            value
                        } else {
                            T::ZERO
                        }
                    }
                    ThresholdType::ToZeroInv => {
                        if value > thresh {
                            T::ZERO
                        } else {
                            value
                        }
                    }
                };
            });
        }

        Ok(Tensor {
            storage: output_storage,
            shape: input.shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    /// Morphological operation (erode/dilate/open/close).
    ///
    /// Border handling is replicate: an out-of-image tap reads the nearest edge
    /// pixel. The morphological identity (255 for erode, 0 for dilate) is only
    /// the seed of the reduction, used when a kernel has no live taps. A
    /// left-neighbour-only dilate of `[1, 2, 3]` is then `[1, 1, 2]`. A full
    /// odd rectangle already contains the edge pixel that replicate would
    /// repeat, so its min/max is unchanged.
    #[allow(clippy::needless_range_loop)]
    fn morphology<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        input: &Tensor<u8, S>,
        typ: MorphologyType,
        kernel: &Tensor<u8, S>,
        iterations: u32,
    ) -> Result<Tensor<u8, S>> {
        let src_data = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let k_data = kernel
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Kernel not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        let (kh, kw) = kernel.shape.hw();
        let (cx, cy) = (kw / 2, kh / 2);

        // An empty image erodes or dilates to an empty image.
        if input.shape.len() == 0 {
            return Ok(Tensor {
                storage: S::new(0, 0u8).map_err(crate::Error::MemoryError)?,
                shape: input.shape,
                dtype: input.dtype,
                _phantom: std::marker::PhantomData,
            });
        }
        // An empty structuring element means OpenCV's default, a 3x3
        // rectangle (`cv::erode` / `cv::dilate` / `cv::morphologyEx` with
        // `noArray()`; iterated, the same as its `2k+1` square). Taken
        // literally it has no taps, and every pixel became the operation's
        // identity (0 for dilate, 255 for erode).
        if kernel.shape.len() == 0 {
            let rect = Tensor {
                storage: S::new(9, 1u8).map_err(crate::Error::MemoryError)?,
                shape: TensorShape::new(1, 3, 3),
                dtype: kernel.dtype,
                _phantom: std::marker::PhantomData,
            };
            return self.morphology(input, typ, &rect, iterations);
        }

        // `Open` and `Close` are compositions, not one min/max pass: open is
        // erode-then-dilate and close is dilate-then-erode. `is_max` below is
        // "not Erode", so without this branch *both* ran a plain dilate - the
        // GPU kernel has always branched here (`gpu_kernels/morphology.rs`).
        // Recursing is the definition itself, iteration count included.
        if typ == MorphologyType::Open || typ == MorphologyType::Close {
            let (first, second) = if typ == MorphologyType::Open {
                (MorphologyType::Erode, MorphologyType::Dilate)
            } else {
                (MorphologyType::Dilate, MorphologyType::Erode)
            };
            let tmp = self.morphology(input, first, kernel, iterations)?;
            return self.morphology(&tmp, second, kernel, iterations);
        }

        // Identity element: does not affect min (erode) or max (dilate)
        let identity = if typ == MorphologyType::Erode {
            255u8
        } else {
            0u8
        };

        if iterations == 0 {
            return Ok(input.clone());
        }

        let mut current = src_data.to_vec();
        let mut next = vec![0u8; src_data.len()];

        // Rectangular kernel (every tap set): separable min/max, bit-identical
        // to the per-tap loop below (see `cpu::morph_rect`). Up to 5x5 the
        // 32-lane per-tap loop is as fast (measured 0.7 vs 1.4 ms at 3x3 on
        // 1920x1080), so small rectangles stay on it.
        let is_rect = kw > 0
            && kh > 0
            && kw * kh > 25
            && k_data.len() >= kh * kw
            && k_data[..kh * kw].iter().all(|&k| k != 0);
        if is_rect && w > 0 && h > 0 {
            let is_max = typ != MorphologyType::Erode;
            let axis_map = |n: usize, c: usize, k: usize| -> Vec<Option<usize>> {
                (0..n + k - 1)
                    .map(|j| {
                        let p = j as isize - c as isize;
                        // Replicate. `n == 0` has no edge to copy.
                        (n > 0).then(|| p.clamp(0, n as isize - 1) as usize)
                    })
                    .collect()
            };
            let col_map = axis_map(w, cx, kw);
            let row_map = axis_map(h, cy, kh);
            for _ in 0..iterations {
                for (src_plane, dst_plane) in current.chunks(h * w).zip(next.chunks_mut(h * w)) {
                    crate::cpu::morph_rect::rect_extremum(
                        src_plane, w, h, dst_plane, kw, kh, &col_map, &row_map, identity, is_max,
                    );
                }
                std::mem::swap(&mut current, &mut next);
            }
            return Ok(Tensor {
                storage: S::from_vec(current).map_err(crate::Error::MemoryError)?,
                shape: input.shape,
                dtype: input.dtype,
                _phantom: std::marker::PhantomData,
            });
        }

        for _ in 0..iterations {
            // CHW planes are eroded/dilated independently (see convolve_2d).
            next.par_chunks_mut(w)
                .enumerate()
                .for_each(|(row_idx, row_out)| {
                    let plane = row_idx / h;
                    let src = &current[plane * h * w..(plane + 1) * h * w];
                    let y = (row_idx % h) as isize;
                    let mut x = 0;

                    // SIMD path (32 pixels at a time)
                    while x + 32 <= w {
                        let mut res_v = u8x32::splat(identity);

                        for ky in 0..kh {
                            let sy_raw = y + ky as isize - cy as isize;

                            for kx in 0..kw {
                                if k_data[ky * kw + kx] == 0 {
                                    continue;
                                }

                                // Replicate the edge row. Skipping the tap is the
                                // dilate/erode identity, which turns a left-neighbour
                                // sample of `[1, 2, 3]` into 0.
                                if h == 0 {
                                    continue;
                                }
                                let sy = sy_raw.clamp(0, h as isize - 1) as usize;
                                let row_src = &src[sy * w..(sy + 1) * w];
                                let sx_base = x as isize + kx as isize - cx as isize;

                                // Load 32 bytes, using identity for out-of-bounds columns
                                let v = if sx_base >= 0 && sx_base as usize + 32 <= w {
                                    let s = sx_base as usize;
                                    let bytes: [u8; 32] = row_src[s..s + 32].try_into().unwrap();
                                    u8x32::from(bytes)
                                } else {
                                    let mut bytes = [identity; 32];
                                    if w > 0 {
                                        for i in 0..32 {
                                            let sx = (sx_base + i as isize).clamp(0, w as isize - 1)
                                                as usize;
                                            bytes[i] = row_src[sx];
                                        }
                                    }
                                    u8x32::from(bytes)
                                };
                                if typ == MorphologyType::Erode {
                                    res_v = res_v.min(v);
                                } else {
                                    res_v = res_v.max(v);
                                }
                            }
                        }

                        let res_arr: [u8; 32] = res_v.into();
                        row_out[x..x + 32].copy_from_slice(&res_arr);
                        x += 32;
                    }

                    // Scalar tail
                    for cx_idx in x..w {
                        let mut val = identity;
                        for ky in 0..kh {
                            let sy_raw = y + ky as isize - cy as isize;
                            for kx in 0..kw {
                                if k_data[ky * kw + kx] == 0 {
                                    continue;
                                }
                                let sx_raw = cx_idx as isize + kx as isize - cx as isize;
                                // Replicate. An empty axis has nothing to copy, so
                                // the reduction seed stands.
                                let v = if w == 0 || h == 0 {
                                    identity
                                } else {
                                    let sy = sy_raw.clamp(0, h as isize - 1) as usize;
                                    let sx = sx_raw.clamp(0, w as isize - 1) as usize;
                                    src[sy * w + sx]
                                };
                                if typ == MorphologyType::Erode {
                                    val = val.min(v);
                                } else {
                                    val = val.max(v);
                                }
                            }
                        }
                        row_out[cx_idx] = val;
                    }
                });
            std::mem::swap(&mut current, &mut next);
        }

        let result = Tensor {
            storage: S::from_vec(current).map_err(crate::Error::MemoryError)?,
            shape: input.shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        };

        Ok(result)
    }

    #[allow(clippy::needless_range_loop)]
    fn warp<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        matrix: &[[T; 3]; 3],
        new_shape: (usize, usize),
        _typ: WarpType,
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        let (nw, nh) = (new_shape.0, new_shape.1);
        // Every CHW plane is warped; the output keeps the channel count. Only
        // a single `nw * nh` plane was produced before, sampled from rows of
        // the whole `c * h` buffer as if it were one plane.
        let c = input.shape.channels.max(1);
        // `cv::warpAffine` / `cv::warpPerspective` reject an empty source
        // (`src.cols > 0 && src.rows > 0`, `_src.total() > 0`): there is no
        // pixel to sample, whatever the destination size. An empty
        // destination is an empty image.
        if input.shape.len() == 0 {
            return Err(crate::Error::InvalidInput(format!(
                "warp: the source image {:?} is empty",
                input.shape
            )));
        }
        if nw * nh == 0 {
            return zeros_tensor(TensorShape::new(c, nh, nw), input.dtype);
        }
        let mut output_storage = S::new(c * nw * nh, T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        dst.par_chunks_mut(nw)
            .enumerate()
            .for_each(|(row_idx, row_out)| {
                let (plane, y) = (row_idx / nh, row_idx % nh);
                let src = &src[plane * h * w..(plane + 1) * h * w];
                for x in 0..nw {
                    let fx = T::from_f32(x as f32);
                    let fy = T::from_f32(y as f32);

                    let sw = matrix[2][0] * fx + matrix[2][1] * fy + matrix[2][2];
                    let sx = (matrix[0][0] * fx + matrix[0][1] * fy + matrix[0][2]) / sw;
                    let sy = (matrix[1][0] * fx + matrix[1][1] * fy + matrix[1][2]) / sw;

                    // The bound is inclusive of the last valid column/row. It was
                    // `sx < w - 1`, which excluded column `w - 1` entirely, so the
                    // final column of every destination row was never written and
                    // kept the zero it was initialised with - while the GPU shader
                    // sampled it correctly. On a 53-wide identity warp that is 89 of
                    // 1961 pixels wrong, and the CPU is the wrong one.
                    //
                    // `x1`/`y1` are then clamped rather than trusted: with `sx`
                    // reaching `w - 1` the naive `x0 + 1` would index one past the
                    // end of the row.
                    // A coordinate within 1/64 px of the edge counts as on it (half
                    // of OpenCV's 1/32 px coordinate quantum) and is clamped. An
                    // exact `[0, w - 1]` test made the result depend on the last
                    // ulp: `-0.05 * 10 + 0.5` is 0.0 rounded step by step here but
                    // -7.45e-9 with a fused multiply-add, which Metal uses, so the
                    // GPU returned 0 where the CPU sampled the edge pixel.
                    let eps = T::from_f32(1.0 / 64.0);
                    let (xmax, ymax) = (T::from_f32((w - 1) as f32), T::from_f32((h - 1) as f32));
                    if sx >= -eps && sx <= xmax + eps && sy >= -eps && sy <= ymax + eps {
                        let sx = if sx < T::ZERO {
                            T::ZERO
                        } else if sx > xmax {
                            xmax
                        } else {
                            sx
                        };
                        let sy = if sy < T::ZERO {
                            T::ZERO
                        } else if sy > ymax {
                            ymax
                        } else {
                            sy
                        };
                        // Bilinear interpolation
                        let x0 = sx.to_f32() as usize;
                        let y0 = sy.to_f32() as usize;
                        let x1 = (x0 + 1).min(w - 1);
                        let y1 = (y0 + 1).min(h - 1);
                        let dx = sx - T::from_f32(x0 as f32);
                        let dy = sy - T::from_f32(y0 as f32);
                        let one = T::ONE;

                        let v00 = src[y0 * w + x0];
                        let v10 = src[y0 * w + x1];
                        let v01 = src[y1 * w + x0];
                        let v11 = src[y1 * w + x1];

                        let val = v00 * (one - dx) * (one - dy)
                            + v10 * dx * (one - dy)
                            + v01 * (one - dx) * dy
                            + v11 * dx * dy;
                        row_out[x] = val;
                    }
                }
            });

        Ok(Tensor {
            storage: output_storage,
            shape: TensorShape::new(c, nh, nw),
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn nms<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        threshold: T,
        window_size: usize,
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        if input.shape.channels != 1 {
            return Err(crate::Error::InvalidInput(format!(
                "nms expects a single-channel response map, got {} channels",
                input.shape.channels
            )));
        }
        let (h, w) = input.shape.hw();
        if input.shape.len() == 0 {
            return zeros_tensor(input.shape, input.dtype);
        }
        let mut output_storage =
            S::new(input.shape.len(), T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;
        let r = (window_size / 2) as isize;

        dst.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
            let center_idx_base = y * w;
            for x in 0..w {
                let val = src[center_idx_base + x];
                if val < threshold {
                    continue;
                }

                let mut is_max = true;
                let center_idx = center_idx_base + x;
                'outer: for j in -r..=r {
                    for i in -r..=r {
                        if i == 0 && j == 0 {
                            continue;
                        }
                        let sy = y as isize + j;
                        let sx = x as isize + i;
                        if sy >= 0 && sy < h as isize && sx >= 0 && sx < w as isize {
                            let neighbor_idx = sy as usize * w + sx as usize;
                            let neighbor_val = src[neighbor_idx];
                            // Suppress if neighbor is strictly greater
                            if neighbor_val > val {
                                is_max = false;
                                break 'outer;
                            }
                            // Tie-breaking: smaller index wins (matches GPU NMS shader)
                            if neighbor_val == val && neighbor_idx < center_idx {
                                is_max = false;
                                break 'outer;
                            }
                        }
                    }
                }
                if is_max {
                    row_out[x] = val;
                }
            }
        });

        Ok(Tensor {
            storage: output_storage,
            shape: input.shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    #[allow(clippy::needless_range_loop)]
    fn nms_boxes<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        iou_threshold: T,
    ) -> Result<Vec<usize>> {
        let data = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        // Based on common patterns, TensorShape is (channels, height, width).
        // Let's assume input is (N, 5).
        let rows = input.shape.height;
        let cols = input.shape.width;
        if cols != 5 {
            return Err(crate::Error::InvalidInput(
                "NMS Boxes expects (N, 5) tensor".into(),
            ));
        }
        // No boxes (a box set with no channels has none either): none kept.
        if input.shape.len() == 0 {
            return Ok(Vec::new());
        }

        // (index, score), by score descending
        let boxes = utils::nms_order((0..rows).map(|i| data[i * 5 + 4].to_f32()));

        let mut kept = Vec::new();
        let mut suppressed = vec![false; rows];

        for i in 0..boxes.len() {
            let (idx1, _) = boxes[i];
            if suppressed[idx1] {
                continue;
            }

            kept.push(idx1);
            let b1 = cv_core::Rect::new(
                data[idx1 * 5].to_f32(),
                data[idx1 * 5 + 1].to_f32(),
                (data[idx1 * 5 + 2] - data[idx1 * 5]).to_f32(),
                (data[idx1 * 5 + 3] - data[idx1 * 5 + 1]).to_f32(),
            );

            for j in (i + 1)..boxes.len() {
                let (idx2, _) = boxes[j];
                if suppressed[idx2] {
                    continue;
                }

                let b2 = cv_core::Rect::new(
                    data[idx2 * 5].to_f32(),
                    data[idx2 * 5 + 1].to_f32(),
                    (data[idx2 * 5 + 2] - data[idx2 * 5]).to_f32(),
                    (data[idx2 * 5 + 3] - data[idx2 * 5 + 1]).to_f32(),
                );
                if b1.iou(&b2) > iou_threshold.to_f32() {
                    suppressed[idx2] = true;
                }
            }
        }

        Ok(kept)
    }

    #[allow(clippy::needless_range_loop)]
    fn nms_rotated_boxes<
        T: Float + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        iou_threshold: T,
    ) -> Result<Vec<usize>> {
        let data = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let rows = input.shape.height;
        let cols = input.shape.width;
        if cols != 6 {
            return Err(crate::Error::InvalidInput(
                "NMS Rotated Boxes expects (N, 6) tensor".into(),
            ));
        }
        // No boxes (a box set with no channels has none either): none kept.
        if input.shape.len() == 0 {
            return Ok(Vec::new());
        }

        // (index, score), by score descending
        let boxes = utils::nms_order((0..rows).map(|i| data[i * 6 + 5]));

        let mut kept = Vec::new();
        let mut suppressed = vec![false; rows];

        for i in 0..boxes.len() {
            let (idx1, _) = boxes[i];
            if suppressed[idx1] {
                continue;
            }

            kept.push(idx1);
            let r1 = cv_core::RotatedRect::new(
                data[idx1 * 6].to_f32(),
                data[idx1 * 6 + 1].to_f32(),
                data[idx1 * 6 + 2].to_f32(),
                data[idx1 * 6 + 3].to_f32(),
                data[idx1 * 6 + 4].to_f32(),
            );

            for j in (i + 1)..boxes.len() {
                let (idx2, _) = boxes[j];
                if suppressed[idx2] {
                    continue;
                }

                let r2 = cv_core::RotatedRect::new(
                    data[idx2 * 6].to_f32(),
                    data[idx2 * 6 + 1].to_f32(),
                    data[idx2 * 6 + 2].to_f32(),
                    data[idx2 * 6 + 3].to_f32(),
                    data[idx2 * 6 + 4].to_f32(),
                );

                if cv_core::rotated_iou(&r1, &r2) > iou_threshold.to_f32() {
                    suppressed[idx2] = true;
                }
            }
        }

        Ok(kept)
    }

    #[allow(clippy::needless_range_loop)]
    fn nms_polygons<T: Float + 'static>(
        &self,
        polygons: &[cv_core::Polygon],
        scores: &[T],
        iou_threshold: T,
    ) -> Result<Vec<usize>> {
        let n = polygons.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if scores.len() != n {
            return Err(crate::Error::InvalidInput(
                "Scores length must match polygons length".into(),
            ));
        }

        let items = utils::nms_order(scores.iter().copied());

        let mut kept = Vec::new();
        let mut suppressed = vec![false; n];

        for i in 0..items.len() {
            let (idx1, _) = items[i];
            if suppressed[idx1] {
                continue;
            }

            kept.push(idx1);
            let p1 = &polygons[idx1];

            for j in (i + 1)..items.len() {
                let (idx2, _) = items[j];
                if suppressed[idx2] {
                    continue;
                }

                let p2 = &polygons[idx2];
                if cv_core::polygon_iou(p1, p2) > iou_threshold.to_f32() {
                    suppressed[idx2] = true;
                }
            }
        }

        Ok(kept)
    }

    fn pointcloud_transform<
        T: Float + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        points: &Tensor<T, S>,
        transform: &[[T; 4]; 4],
    ) -> Result<Tensor<T, S>> {
        let src = points
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Points not on CPU".into()))?;
        // No points (a cloud with no channels has none either): no output.
        if points.shape.len() == 0 {
            return zeros_tensor(points.shape, points.dtype);
        }
        crate::context::check_homogeneous_points(&points.shape)?;
        let num_points = points.shape.height;
        let mut output_storage =
            S::new(num_points * 4, T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        dst.par_chunks_mut(4)
            .enumerate()
            .for_each(|(i, point_out)| {
                let px = src[i * 4];
                let py = src[i * 4 + 1];
                let pz = src[i * 4 + 2];
                let pw = src[i * 4 + 3];

                point_out[0] = transform[0][0] * px
                    + transform[0][1] * py
                    + transform[0][2] * pz
                    + transform[0][3] * pw;
                point_out[1] = transform[1][0] * px
                    + transform[1][1] * py
                    + transform[1][2] * pz
                    + transform[1][3] * pw;
                point_out[2] = transform[2][0] * px
                    + transform[2][1] * py
                    + transform[2][2] * pz
                    + transform[2][3] * pw;
                point_out[3] = transform[3][0] * px
                    + transform[3][1] * py
                    + transform[3][2] * pz
                    + transform[3][3] * pw;
            });

        Ok(Tensor {
            storage: output_storage,
            shape: points.shape,
            dtype: points.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn pointcloud_normals<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        points: &Tensor<T, S>,
        k_neighbors: u32,
    ) -> Result<Tensor<T, S>> {
        use nalgebra::{Matrix3, Vector3};

        let src = points
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Points not on CPU".into()))?;
        // No points (a cloud with no channels has none either): no normals.
        if points.shape.len() == 0 {
            return zeros_tensor(points.shape, points.dtype);
        }

        // Special case for f32 since the implementation uses rstar and specific eigensolver
        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            let src_f32: &[f32] = bytemuck::cast_slice(src);
            let num_points = points.shape.height;
            let mut normals_storage =
                S::new(num_points * 4, T::ZERO).map_err(crate::Error::MemoryError)?;
            let dst = normals_storage
                .as_mut_slice()
                .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;
            let dst_f32: &mut [f32] = bytemuck::cast_slice_mut(dst);

            let k = k_neighbors as usize;
            let pts: Vec<Vector3<f32>> = (0..num_points)
                .map(|i| Vector3::new(src_f32[i * 4], src_f32[i * 4 + 1], src_f32[i * 4 + 2]))
                .collect();

            // Use a KD-tree for efficient search. Index in 3-D only: packing the
            // point index into a 4th component would add `i^2` to every distance
            // and bias each neighborhood toward low indices.
            let tree = rstar::RTree::bulk_load(
                (0..num_points)
                    .map(|i| [src_f32[i * 4], src_f32[i * 4 + 1], src_f32[i * 4 + 2]])
                    .collect::<Vec<[f32; 3]>>(),
            );

            dst_f32
                .par_chunks_mut(4)
                .enumerate()
                .for_each(|(i, normal_out)| {
                    let p = pts[i];

                    // Find neighbors
                    let neighbors = tree
                        .nearest_neighbor_iter([p.x, p.y, p.z])
                        .take(k)
                        .map(|neighbor| Vector3::new(neighbor[0], neighbor[1], neighbor[2]))
                        .collect::<Vec<_>>();

                    if neighbors.len() < 3 {
                        normal_out[0] = 0.0;
                        normal_out[1] = 0.0;
                        normal_out[2] = 1.0;
                        normal_out[3] = 0.0;
                        return;
                    }

                    // Compute centroid
                    let centroid = neighbors.iter().sum::<Vector3<f32>>() / neighbors.len() as f32;

                    // Compute covariance matrix
                    let mut cov = Matrix3::zeros();
                    for q in neighbors {
                        let diff = q - centroid;
                        cov += diff * diff.transpose();
                    }

                    // Analytic minimum eigenvector — Open3D / Geometric Tools RobustEigenSymmetric3x3.
                    let max_c = {
                        let mut m = 0.0f32;
                        for r in 0..3 {
                            for c in 0..3 {
                                let v = cov[(r, c)].abs();
                                if v > m {
                                    m = v;
                                }
                            }
                        }
                        m
                    };
                    let normal_vec: Vector3<f32> = if max_c < 1e-30 {
                        Vector3::z()
                    } else {
                        let s = 1.0 / max_c;
                        let a00 = cov[(0, 0)] * s;
                        let a01 = cov[(0, 1)] * s;
                        let a02 = cov[(0, 2)] * s;
                        let a11 = cov[(1, 1)] * s;
                        let a12 = cov[(1, 2)] * s;
                        let a22 = cov[(2, 2)] * s;
                        let norm_sq = a01 * a01 + a02 * a02 + a12 * a12;
                        let q = (a00 + a11 + a22) / 3.0;
                        let b00 = a00 - q;
                        let b11 = a11 - q;
                        let b22 = a22 - q;
                        let p_val =
                            ((b00 * b00 + b11 * b11 + b22 * b22 + 2.0 * norm_sq) / 6.0).sqrt();
                        if p_val < 1e-10 {
                            Vector3::z()
                        } else {
                            let c00 = b11 * b22 - a12 * a12;
                            let c01 = a01 * b22 - a12 * a02;
                            let c02 = a01 * a12 - b11 * a02;
                            let det = (b00 * c00 - a01 * c01 + a02 * c02) / (p_val * p_val * p_val);
                            let half_det = (det * 0.5_f32).clamp(-1.0, 1.0);
                            let angle = half_det.acos() / 3.0;
                            const TWO_THIRDS_PI: f32 = 2.094_395_1;
                            let eval_min = q + p_val * (angle + TWO_THIRDS_PI).cos() * 2.0;
                            let r0 = Vector3::new(a00 - eval_min, a01, a02);
                            let r1 = Vector3::new(a01, a11 - eval_min, a12);
                            let r2 = Vector3::new(a02, a12, a22 - eval_min);
                            let r0xr1 = r0.cross(&r1);
                            let r0xr2 = r0.cross(&r2);
                            let r1xr2 = r1.cross(&r2);
                            let d0 = r0xr1.norm_squared();
                            let d1 = r0xr2.norm_squared();
                            let d2 = r1xr2.norm_squared();
                            let best = if d0 >= d1 && d0 >= d2 {
                                r0xr1
                            } else if d1 >= d2 {
                                r0xr2
                            } else {
                                r1xr2
                            };
                            let len = best.norm();
                            if len < 1e-10 {
                                Vector3::z()
                            } else {
                                best / len
                            }
                        }
                    };
                    // Orient toward origin (flip if pointing away).
                    let flip = normal_vec.dot(&(-p)) < 0.0;
                    normal_out[0] = if flip { -normal_vec.x } else { normal_vec.x };
                    normal_out[1] = if flip { -normal_vec.y } else { normal_vec.y };
                    normal_out[2] = if flip { -normal_vec.z } else { normal_vec.z };
                    normal_out[3] = 0.0;
                });

            Ok(Tensor {
                storage: normals_storage,
                shape: points.shape,
                dtype: points.dtype,
                _phantom: std::marker::PhantomData,
            })
        } else {
            Err(crate::Error::NotSupported(
                "pointcloud_normals currently only supports f32 on CPU".into(),
            ))
        }
    }

    fn tsdf_integrate<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        depth_image: &Tensor<T, S>,
        camera_pose: &[[T; 4]; 4], // World-to-camera
        intrinsics: &[T; 4],
        voxel_volume: &mut Tensor<T, S>,
        voxel_size: T,
        truncation: T,
    ) -> Result<()> {
        let depth = depth_image
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Depth not on CPU".into()))?;
        let voxels = voxel_volume
            .storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Voxels not on CPU".into()))?;

        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            let depth_f32: &[f32] = bytemuck::cast_slice(depth);
            let voxels_f32: &mut [f32] = bytemuck::cast_slice_mut(voxels);
            let camera_pose_f32: [[f32; 4]; 4] = [
                [
                    camera_pose[0][0].to_f32(),
                    camera_pose[0][1].to_f32(),
                    camera_pose[0][2].to_f32(),
                    camera_pose[0][3].to_f32(),
                ],
                [
                    camera_pose[1][0].to_f32(),
                    camera_pose[1][1].to_f32(),
                    camera_pose[1][2].to_f32(),
                    camera_pose[1][3].to_f32(),
                ],
                [
                    camera_pose[2][0].to_f32(),
                    camera_pose[2][1].to_f32(),
                    camera_pose[2][2].to_f32(),
                    camera_pose[2][3].to_f32(),
                ],
                [
                    camera_pose[3][0].to_f32(),
                    camera_pose[3][1].to_f32(),
                    camera_pose[3][2].to_f32(),
                    camera_pose[3][3].to_f32(),
                ],
            ];
            let intrinsics_f32: [f32; 4] = [
                intrinsics[0].to_f32(),
                intrinsics[1].to_f32(),
                intrinsics[2].to_f32(),
                intrinsics[3].to_f32(),
            ];
            let voxel_size_f32 = voxel_size.to_f32();
            let truncation_f32 = truncation.to_f32();

            let (img_h, img_w) = depth_image.shape.hw();
            let (vx, vy, vz) = (
                voxel_volume.shape.width,
                voxel_volume.shape.height,
                voxel_volume.shape.channels,
            );

            if vx == 0 || vy == 0 || vz < 2 {
                return Err(crate::Error::InvalidInput(
                    format!(
                        "TSDF volume must have at least 2 depth slices, got {}x{}x{}",
                        vx, vy, vz
                    ),
                ));
            }
            // An empty depth image observes nothing: the volume is unchanged.
            // A depth plane with no channels has no samples to read.
            if depth_image.shape.len() == 0 {
                return Ok(());
            }

            let fx = intrinsics_f32[0];
            let fy = intrinsics_f32[1];
            let cx = intrinsics_f32[2];
            let cy = intrinsics_f32[3];

            voxels_f32
                .par_chunks_mut(vx * vy * 2)
                .enumerate()
                .for_each(|(z_idx, plane)| {
                    for y_idx in 0..vy {
                        for x_idx in 0..vx {
                            let p_world = [
                                (x_idx as f32 + 0.5) * voxel_size_f32,
                                (y_idx as f32 + 0.5) * voxel_size_f32,
                                (z_idx as f32 + 0.5) * voxel_size_f32,
                            ];

                            let px = camera_pose_f32[0][0] * p_world[0]
                                + camera_pose_f32[0][1] * p_world[1]
                                + camera_pose_f32[0][2] * p_world[2]
                                + camera_pose_f32[0][3];
                            let py = camera_pose_f32[1][0] * p_world[0]
                                + camera_pose_f32[1][1] * p_world[1]
                                + camera_pose_f32[1][2] * p_world[2]
                                + camera_pose_f32[1][3];
                            let pz = camera_pose_f32[2][0] * p_world[0]
                                + camera_pose_f32[2][1] * p_world[1]
                                + camera_pose_f32[2][2] * p_world[2]
                                + camera_pose_f32[2][3];

                            if pz <= 0.0 {
                                continue;
                            }

                            let u = (px * fx / pz + cx).round() as i32;
                            let v = (py * fy / pz + cy).round() as i32;

                            if u < 0 || u >= img_w as i32 || v < 0 || v >= img_h as i32 {
                                continue;
                            }

                            let d = depth_f32[v as usize * img_w + u as usize];
                            // Written so that a NaN depth, a missing
                            // measurement, fails it and is skipped too.
                            if !(d > 0.0 && d <= 10.0) {
                                continue;
                            }

                            let dist = d - pz;
                            if dist < -truncation_f32 {
                                continue;
                            }

                            let tsdf_val = (dist / truncation_f32).clamp(-1.0, 1.0);
                            let v_idx = (y_idx * vx + x_idx) * 2;

                            let old_v = plane[v_idx];
                            let old_w = plane[v_idx + 1];

                            // The mean is over the weight summed here; only
                            // the stored weight is capped. Dividing by the
                            // capped one added `tsdf_val / 50` on every
                            // frame once the voxel was full.
                            let sum_w = old_w + 1.0;
                            plane[v_idx] = (old_v * old_w + tsdf_val) / sum_w;
                            plane[v_idx + 1] = sum_w.min(50.0);
                        }
                    }
                });

            Ok(())
        } else {
            Err(crate::Error::NotSupported(
                "tsdf_integrate currently only supports f32 on CPU".into(),
            ))
        }
    }

    fn tsdf_raycast<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        tsdf_volume: &Tensor<T, S>,
        camera_pose: &[[T; 4]; 4],
        intrinsics: &[T; 4],
        image_size: (u32, u32),
        depth_range: (T, T),
        voxel_size: T,
        _truncation: T,
    ) -> Result<Tensor<T, S>> {
        // Volume layout: shape.width = vol_x, shape.height = vol_y,
        // shape.channels = vol_z * 2 (interleaved tsdf + weight per voxel).
        let vol_data = tsdf_volume
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("TSDF volume not on CPU".into()))?;

        let vx = tsdf_volume.shape.width;
        let vy = tsdf_volume.shape.height;
        let vz = tsdf_volume.shape.channels / 2;

        let (img_h, img_w) = (image_size.1 as usize, image_size.0 as usize);

        let fx = intrinsics[0].to_f32();
        let fy = intrinsics[1].to_f32();
        let cx = intrinsics[2].to_f32();
        let cy = intrinsics[3].to_f32();

        let vs = voxel_size.to_f32();
        let d_min = depth_range.0.to_f32();
        let d_max = depth_range.1.to_f32();

        // Camera pose is world-to-camera; we need camera-to-world (inverse).
        // Extract rotation R (3x3) and translation t from the 4x4 matrix.
        // For a rigid transform [R|t], inverse is [R^T | -R^T * t].
        let p: [[f32; 4]; 4] = [
            [
                camera_pose[0][0].to_f32(),
                camera_pose[0][1].to_f32(),
                camera_pose[0][2].to_f32(),
                camera_pose[0][3].to_f32(),
            ],
            [
                camera_pose[1][0].to_f32(),
                camera_pose[1][1].to_f32(),
                camera_pose[1][2].to_f32(),
                camera_pose[1][3].to_f32(),
            ],
            [
                camera_pose[2][0].to_f32(),
                camera_pose[2][1].to_f32(),
                camera_pose[2][2].to_f32(),
                camera_pose[2][3].to_f32(),
            ],
            [
                camera_pose[3][0].to_f32(),
                camera_pose[3][1].to_f32(),
                camera_pose[3][2].to_f32(),
                camera_pose[3][3].to_f32(),
            ],
        ];
        // R^T
        let rt = [
            [p[0][0], p[1][0], p[2][0]],
            [p[0][1], p[1][1], p[2][1]],
            [p[0][2], p[1][2], p[2][2]],
        ];
        // Camera origin in world = -R^T * t
        let cam_origin = [
            -(rt[0][0] * p[0][3] + rt[0][1] * p[1][3] + rt[0][2] * p[2][3]),
            -(rt[1][0] * p[0][3] + rt[1][1] * p[1][3] + rt[1][2] * p[2][3]),
            -(rt[2][0] * p[0][3] + rt[2][1] * p[1][3] + rt[2][2] * p[2][3]),
        ];

        // Output: 4-channel image (depth + 3 normal components) packed as channels.
        // Shape: channels=4, height=img_h, width=img_w
        let out_len = 4 * img_h * img_w;
        let mut out_data = vec![T::ZERO; out_len];

        // Helper to get TSDF value at integer voxel coordinates
        let get_tsdf = |ix: usize, iy: usize, iz: usize| -> f32 {
            if ix >= vx || iy >= vy || iz >= vz {
                return 1.0;
            }
            let plane_stride = vx * vy * 2;
            let idx = iz * plane_stride + (iy * vx + ix) * 2;
            vol_data[idx].to_f32()
        };

        // Trilinear interpolation of TSDF
        let sample_tsdf = |wx: f32, wy: f32, wz: f32| -> f32 {
            // Convert world coords to voxel coords
            let vxf = wx / vs - 0.5;
            let vyf = wy / vs - 0.5;
            let vzf = wz / vs - 0.5;

            if vxf < 0.0 || vyf < 0.0 || vzf < 0.0 {
                return 1.0;
            }

            let ix = vxf as usize;
            let iy = vyf as usize;
            let iz = vzf as usize;

            if ix + 1 >= vx || iy + 1 >= vy || iz + 1 >= vz {
                return 1.0;
            }

            let fx = vxf - ix as f32;
            let fy = vyf - iy as f32;
            let fz = vzf - iz as f32;

            let c000 = get_tsdf(ix, iy, iz);
            let c100 = get_tsdf(ix + 1, iy, iz);
            let c010 = get_tsdf(ix, iy + 1, iz);
            let c110 = get_tsdf(ix + 1, iy + 1, iz);
            let c001 = get_tsdf(ix, iy, iz + 1);
            let c101 = get_tsdf(ix + 1, iy, iz + 1);
            let c011 = get_tsdf(ix, iy + 1, iz + 1);
            let c111 = get_tsdf(ix + 1, iy + 1, iz + 1);

            let c00 = c000 * (1.0 - fx) + c100 * fx;
            let c10 = c010 * (1.0 - fx) + c110 * fx;
            let c01 = c001 * (1.0 - fx) + c101 * fx;
            let c11 = c011 * (1.0 - fx) + c111 * fx;

            let c0 = c00 * (1.0 - fy) + c10 * fy;
            let c1 = c01 * (1.0 - fy) + c11 * fy;

            c0 * (1.0 - fz) + c1 * fz
        };

        // Step size for ray marching (half a voxel)
        let step = vs * 0.5;

        // Planar CHW, the same layout as every other multichannel tensor:
        // channel c of pixel p lives at c*(H*W) + p.
        let plane = img_h * img_w;
        let (out_depth, out_normals) = out_data.split_at_mut(plane);
        let (out_nx, out_ny_nz) = out_normals.split_at_mut(plane);
        let (out_ny, out_nz) = out_ny_nz.split_at_mut(plane);
        let row_len = img_w.max(1);
        let rows = out_depth
            .par_chunks_mut(row_len)
            .zip(out_nx.par_chunks_mut(row_len))
            .zip(out_ny.par_chunks_mut(row_len))
            .zip(out_nz.par_chunks_mut(row_len));

        // For each pixel, cast a ray
        rows.enumerate().for_each(|(v, (((row_depth, row_nx), row_ny), row_nz))| {
            for u in 0..img_w {
                // Compute ray direction in camera space
                let dx = (u as f32 - cx) / fx;
                let dy = (v as f32 - cy) / fy;
                let dz = 1.0_f32;

                // Transform ray direction to world space using R^T
                let dir = [
                    rt[0][0] * dx + rt[0][1] * dy + rt[0][2] * dz,
                    rt[1][0] * dx + rt[1][1] * dy + rt[1][2] * dz,
                    rt[2][0] * dx + rt[2][1] * dy + rt[2][2] * dz,
                ];
                let dir_len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
                let dir = [dir[0] / dir_len, dir[1] / dir_len, dir[2] / dir_len];

                // March along the ray
                let mut t = d_min;
                let mut prev_tsdf = 1.0_f32;
                let mut found = false;
                let mut hit_depth = 0.0_f32;
                let mut hit_pos = [0.0_f32; 3];

                while t < d_max {
                    let pos = [
                        cam_origin[0] + dir[0] * t,
                        cam_origin[1] + dir[1] * t,
                        cam_origin[2] + dir[2] * t,
                    ];

                    let tsdf_val = sample_tsdf(pos[0], pos[1], pos[2]);

                    // Detect zero-crossing (positive to negative)
                    if prev_tsdf > 0.0 && tsdf_val < 0.0 {
                        // Linear interpolation to find exact crossing. It
                        // lies before `t`, whose sample is negative.
                        let t_cross = t + step * tsdf_val / (prev_tsdf - tsdf_val);
                        // Clamp to avoid going backwards
                        let t_cross = if t_cross < t - step {
                            t - step
                        } else {
                            t_cross
                        };
                        // Depth is camera-frame Z, as `tsdf_integrate` reads
                        // it and the GPU writes it; `t_cross` is the distance
                        // along the unit ray `(dx, dy, 1) / dir_len`.
                        hit_depth = t_cross / dir_len;
                        hit_pos = [
                            cam_origin[0] + dir[0] * t_cross,
                            cam_origin[1] + dir[1] * t_cross,
                            cam_origin[2] + dir[2] * t_cross,
                        ];
                        found = true;
                        break;
                    }

                    prev_tsdf = tsdf_val;
                    t += step;
                }

                if found {
                    // Compute normal via central differences of TSDF
                    let eps = vs * 0.5;
                    let gx = sample_tsdf(hit_pos[0] + eps, hit_pos[1], hit_pos[2])
                        - sample_tsdf(hit_pos[0] - eps, hit_pos[1], hit_pos[2]);
                    let gy = sample_tsdf(hit_pos[0], hit_pos[1] + eps, hit_pos[2])
                        - sample_tsdf(hit_pos[0], hit_pos[1] - eps, hit_pos[2]);
                    let gz = sample_tsdf(hit_pos[0], hit_pos[1], hit_pos[2] + eps)
                        - sample_tsdf(hit_pos[0], hit_pos[1], hit_pos[2] - eps);
                    let norm_len = (gx * gx + gy * gy + gz * gz).sqrt();
                    let (nx, ny, nz) = if norm_len > 1e-10 {
                        (gx / norm_len, gy / norm_len, gz / norm_len)
                    } else {
                        (0.0, 0.0, 1.0)
                    };
                    row_depth[u] = T::from_f32(hit_depth);
                    row_nx[u] = T::from_f32(nx);
                    row_ny[u] = T::from_f32(ny);
                    row_nz[u] = T::from_f32(nz);
                }
                // else: all zeros (no hit)
            }
        });

        let out_shape = TensorShape::new(4, img_h, img_w);
        Tensor::from_vec(out_data, out_shape)
            .map_err(|e| crate::Error::RuntimeError(format!("{e}")))
    }

    fn remap<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
        S2: Storage<f32> + 'static,
    >(
        &self,
        _input: &Tensor<T, S>,
        _map_x: &Tensor<f32, S2>,
        _map_y: &Tensor<f32, S2>,
        _interpolation: crate::context::Interpolation,
        _border_mode: crate::context::BorderMode<T>,
    ) -> Result<Tensor<T, S>> {
        Err(crate::Error::NotSupported(
            "remap not yet implemented on CPU backend".into(),
        ))
    }

    fn undistort<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        _input: &Tensor<T, S>,
        _intrinsics: &cv_core::CameraIntrinsics,
        _distortion: &cv_core::Distortion,
        _rectification: &nalgebra::Matrix3<f64>,
        _new_intrinsics: &cv_core::CameraIntrinsics,
        _interpolation: crate::context::Interpolation,
        _border_mode: crate::context::BorderMode<T>,
    ) -> Result<Tensor<T, S>> {
        Err(crate::Error::NotSupported(
            "undistort not yet implemented on CPU backend".into(),
        ))
    }

    fn tsdf_extract_mesh<
        T: Float + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        tsdf_volume: &Tensor<T, S>,
        voxel_size: T,
        iso_level: T,
        max_triangles: u32,
    ) -> Result<Vec<crate::gpu_kernels::marching_cubes::Vertex>> {
        use crate::gpu_kernels::marching_cubes::Vertex;

        // Volume layout: shape.width = vol_x, shape.height = vol_y,
        // shape.channels = vol_z * 2 (interleaved tsdf + weight per voxel).
        let vol_data = tsdf_volume
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("TSDF volume not on CPU".into()))?;

        let vx = tsdf_volume.shape.width;
        let vy = tsdf_volume.shape.height;
        let vz = tsdf_volume.shape.channels / 2;

        let vs = voxel_size.to_f32();
        let iso = iso_level.to_f32();

        // TSDF value at integer voxel coordinates, or `None` if the voxel has
        // never been observed (weight zero) or lies outside the volume. An
        // unobserved voxel's value is a placeholder, not a distance.
        let get_tsdf = |ix: usize, iy: usize, iz: usize| -> Option<f32> {
            if ix >= vx || iy >= vy || iz >= vz {
                return None;
            }
            let idx = iz * (vx * vy * 2) + (iy * vx + ix) * 2;
            (vol_data[idx + 1].to_f32() > 0.0).then(|| vol_data[idx].to_f32())
        };

        // Standard marching cubes corner offsets (Paul Bourke numbering):
        //   0:(0,0,0) 1:(1,0,0) 2:(1,1,0) 3:(0,1,0)
        //   4:(0,0,1) 5:(1,0,1) 6:(1,1,1) 7:(0,1,1)
        let corner_offsets: [(usize, usize, usize); 8] = [
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        ];

        // Edge-to-corner mapping (12 edges)
        let edge_vertices: [[usize; 2]; 12] = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];

        // Marching cubes edge table (256 entries)
        #[rustfmt::skip]
        let mc_edge_table: [i32; 256] = [
            0x0, 0x109, 0x203, 0x30a, 0x406, 0x50f, 0x605, 0x70c, 0x80c, 0x905, 0xa0f, 0xb06,
            0xc0a, 0xd03, 0xe09, 0xf00, 0x190, 0x99, 0x393, 0x29a, 0x596, 0x49f, 0x795, 0x69c,
            0x99c, 0x895, 0xb9f, 0xa96, 0xd9a, 0xc93, 0xf99, 0xe90, 0x230, 0x339, 0x33, 0x13a,
            0x636, 0x73f, 0x435, 0x53c, 0xa3c, 0xb35, 0x83f, 0x936, 0xe3a, 0xf33, 0xc39, 0xd30,
            0x3a0, 0x2a9, 0x1a3, 0xaa, 0x7a6, 0x6af, 0x5a5, 0x4ac, 0xbac, 0xaa5, 0x9af, 0x8a6,
            0xfaa, 0xea3, 0xda9, 0xca0, 0x460, 0x569, 0x663, 0x76a, 0x66, 0x16f, 0x265, 0x36c,
            0xc6c, 0xd65, 0xe6f, 0xf66, 0x86a, 0x963, 0xa69, 0xb60, 0x5f0, 0x4f9, 0x7f3, 0x6fa,
            0x1f6, 0xff, 0x3f5, 0x2fc, 0xdfc, 0xcf5, 0xfff, 0xef6, 0x9fa, 0x8f3, 0xbf9, 0xaf0,
            0x650, 0x759, 0x453, 0x55a, 0x256, 0x35f, 0x55, 0x15c, 0xe5c, 0xf55, 0xc5f, 0xd56,
            0xa5a, 0xb53, 0x859, 0x950, 0x7c0, 0x6c9, 0x5c3, 0x4ca, 0x3c6, 0x2cf, 0x1c5, 0xcc,
            0xfcc, 0xec5, 0xdcf, 0xcc6, 0xbca, 0xac3, 0x9c9, 0x8c0, 0x8c0, 0x9c9, 0xac3, 0xbca,
            0xcc6, 0xdcf, 0xec5, 0xfcc, 0xcc, 0x1c5, 0x2cf, 0x3c6, 0x4ca, 0x5c3, 0x6c9, 0x7c0,
            0x950, 0x859, 0xb53, 0xa5a, 0xd56, 0xc5f, 0xf55, 0xe5c, 0x15c, 0x55, 0x35f, 0x256,
            0x55a, 0x453, 0x759, 0x650, 0xaf0, 0xbf9, 0x8f3, 0x9fa, 0xef6, 0xfff, 0xcf5, 0xdfc,
            0x2fc, 0x3f5, 0xff, 0x1f6, 0x6fa, 0x7f3, 0x4f9, 0x5f0, 0xb60, 0xa69, 0x963, 0x86a,
            0xf66, 0xe6f, 0xd65, 0xc6c, 0x36c, 0x265, 0x16f, 0x66, 0x76a, 0x663, 0x569, 0x460,
            0xca0, 0xda9, 0xea3, 0xfaa, 0x8a6, 0x9af, 0xaa5, 0xbac, 0x4ac, 0x5a5, 0x6af, 0x7a6,
            0xaa, 0x1a3, 0x2a9, 0x3a0, 0xd30, 0xc39, 0xf33, 0xe3a, 0x936, 0x83f, 0xb35, 0xa3c,
            0x53c, 0x435, 0x73f, 0x636, 0x13a, 0x33, 0x339, 0x230, 0xe90, 0xf99, 0xc93, 0xd9a,
            0xa96, 0xb9f, 0x895, 0x99c, 0x69c, 0x795, 0x49f, 0x596, 0x29a, 0x393, 0x99, 0x190,
            0xf00, 0xe09, 0xd03, 0xc0a, 0xb06, 0xa0f, 0x905, 0x80c, 0x70c, 0x605, 0x50f, 0x406,
            0x30a, 0x203, 0x109, 0x0,
        ];

        // Marching cubes triangle table (Paul Bourke)
        #[rustfmt::skip]
        let tri_table: [[i32; 16]; 256] = [
            [-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 8, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 1, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 8, 3, 9, 8, 1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 2,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 8, 3, 1, 2,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 2,10, 0, 2, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 2, 8, 3, 2,10, 8,10, 9, 8,-1,-1,-1,-1,-1,-1,-1],
            [ 3,11, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0,11, 2, 8,11, 0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 9, 0, 2, 3,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1,11, 2, 1, 9,11, 9, 8,11,-1,-1,-1,-1,-1,-1,-1],
            [ 3,10, 1,11,10, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0,10, 1, 0, 8,10, 8,11,10,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 9, 0, 3,11, 9,11,10, 9,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 8,10,10, 8,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 7, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 3, 0, 7, 3, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 1, 9, 8, 4, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 1, 9, 4, 7, 1, 7, 3, 1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 2,10, 8, 4, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 4, 7, 3, 0, 4, 1, 2,10,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 2,10, 9, 0, 2, 8, 4, 7,-1,-1,-1,-1,-1,-1,-1],
            [ 2,10, 9, 2, 9, 7, 2, 7, 3, 7, 9, 4,-1,-1,-1,-1],
            [ 8, 4, 7, 3,11, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [11, 4, 7,11, 2, 4, 2, 0, 4,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 0, 1, 8, 4, 7, 2, 3,11,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 7,11, 9, 4,11, 9,11, 2, 9, 2, 1,-1,-1,-1,-1],
            [ 3,10, 1, 3,11,10, 7, 8, 4,-1,-1,-1,-1,-1,-1,-1],
            [ 1,11,10, 1, 4,11, 1, 0, 4, 7,11, 4,-1,-1,-1,-1],
            [ 4, 7, 8, 9, 0,11, 9,11,10,11, 0, 3,-1,-1,-1,-1],
            [ 4, 7,11, 4,11, 9, 9,11,10,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 5, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 5, 4, 0, 8, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 5, 4, 1, 5, 0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 8, 5, 4, 8, 3, 5, 3, 1, 5,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 2,10, 9, 5, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 0, 8, 1, 2,10, 4, 9, 5,-1,-1,-1,-1,-1,-1,-1],
            [ 5, 2,10, 5, 4, 2, 4, 0, 2,-1,-1,-1,-1,-1,-1,-1],
            [ 2,10, 5, 3, 2, 5, 3, 5, 4, 3, 4, 8,-1,-1,-1,-1],
            [ 9, 5, 4, 2, 3,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0,11, 2, 0, 8,11, 4, 9, 5,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 5, 4, 0, 1, 5, 2, 3,11,-1,-1,-1,-1,-1,-1,-1],
            [ 2, 1, 5, 2, 5, 8, 2, 8,11, 4, 8, 5,-1,-1,-1,-1],
            [10, 3,11,10, 1, 3, 9, 5, 4,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 9, 5, 0, 8, 1, 8,10, 1, 8,11,10,-1,-1,-1,-1],
            [ 5, 4, 0, 5, 0,11, 5,11,10,11, 0, 3,-1,-1,-1,-1],
            [ 5, 4, 8, 5, 8,10,10, 8,11,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 7, 8, 5, 7, 9,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 3, 0, 9, 5, 3, 5, 7, 3,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 7, 8, 0, 1, 7, 1, 5, 7,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 5, 3, 3, 5, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 7, 8, 9, 5, 7,10, 1, 2,-1,-1,-1,-1,-1,-1,-1],
            [10, 1, 2, 9, 5, 0, 5, 3, 0, 5, 7, 3,-1,-1,-1,-1],
            [ 8, 0, 2, 8, 2, 5, 8, 5, 7,10, 5, 2,-1,-1,-1,-1],
            [ 2,10, 5, 2, 5, 3, 3, 5, 7,-1,-1,-1,-1,-1,-1,-1],
            [ 7, 9, 5, 7, 8, 9, 3,11, 2,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 5, 7, 9, 7, 2, 9, 2, 0, 2, 7,11,-1,-1,-1,-1],
            [ 2, 3,11, 0, 1, 8, 1, 7, 8, 1, 5, 7,-1,-1,-1,-1],
            [11, 2, 1,11, 1, 7, 7, 1, 5,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 5, 8, 8, 5, 7,10, 1, 3,10, 3,11,-1,-1,-1,-1],
            [ 5, 7, 0, 5, 0, 9, 7,11, 0, 1, 0,10,11,10, 0,-1],
            [11,10, 0,11, 0, 3,10, 5, 0, 8, 0, 7, 5, 7, 0,-1],
            [11,10, 5, 7,11, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [10, 6, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 8, 3, 5,10, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 0, 1, 5,10, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 8, 3, 1, 9, 8, 5,10, 6,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 6, 5, 2, 6, 1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 6, 5, 1, 2, 6, 3, 0, 8,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 6, 5, 9, 0, 6, 0, 2, 6,-1,-1,-1,-1,-1,-1,-1],
            [ 5, 9, 8, 5, 8, 2, 5, 2, 6, 3, 2, 8,-1,-1,-1,-1],
            [ 2, 3,11,10, 6, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [11, 0, 8,11, 2, 0,10, 6, 5,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 1, 9, 2, 3,11, 5,10, 6,-1,-1,-1,-1,-1,-1,-1],
            [ 5,10, 6, 1, 9, 2, 9,11, 2, 9, 8,11,-1,-1,-1,-1],
            [ 6, 3,11, 6, 5, 3, 5, 1, 3,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 8,11, 0,11, 5, 0, 5, 1, 5,11, 6,-1,-1,-1,-1],
            [ 3,11, 6, 0, 3, 6, 0, 6, 5, 0, 5, 9,-1,-1,-1,-1],
            [ 6, 5, 9, 6, 9,11,11, 9, 8,-1,-1,-1,-1,-1,-1,-1],
            [ 5,10, 6, 4, 7, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 3, 0, 4, 7, 3, 6, 5,10,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 9, 0, 5,10, 6, 8, 4, 7,-1,-1,-1,-1,-1,-1,-1],
            [10, 6, 5, 1, 9, 7, 1, 7, 3, 7, 9, 4,-1,-1,-1,-1],
            [ 6, 1, 2, 6, 5, 1, 4, 7, 8,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 2, 5, 5, 2, 6, 3, 0, 4, 3, 4, 7,-1,-1,-1,-1],
            [ 8, 4, 7, 9, 0, 5, 0, 6, 5, 0, 2, 6,-1,-1,-1,-1],
            [ 7, 3, 9, 7, 9, 4, 3, 2, 9, 5, 9, 6, 2, 6, 9,-1],
            [ 3,11, 2, 7, 8, 4,10, 6, 5,-1,-1,-1,-1,-1,-1,-1],
            [ 5,10, 6, 4, 7, 2, 4, 2, 0, 2, 7,11,-1,-1,-1,-1],
            [ 0, 1, 9, 4, 7, 8, 2, 3,11, 5,10, 6,-1,-1,-1,-1],
            [ 9, 2, 1, 9,11, 2, 9, 4,11, 7,11, 4, 5,10, 6,-1],
            [ 8, 4, 7, 3,11, 5, 3, 5, 1, 5,11, 6,-1,-1,-1,-1],
            [ 5, 1,11, 5,11, 6, 1, 0,11, 7,11, 4, 0, 4,11,-1],
            [ 0, 5, 9, 0, 6, 5, 0, 3, 6,11, 6, 3, 8, 4, 7,-1],
            [ 6, 5, 9, 6, 9,11, 4, 7, 9, 7,11, 9,-1,-1,-1,-1],
            [10, 4, 9, 6, 4,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 4,10, 6, 4, 9,10, 0, 8, 3,-1,-1,-1,-1,-1,-1,-1],
            [10, 0, 1,10, 6, 0, 6, 4, 0,-1,-1,-1,-1,-1,-1,-1],
            [ 8, 3, 1, 8, 1, 6, 8, 6, 4, 6, 1,10,-1,-1,-1,-1],
            [ 1, 4, 9, 1, 2, 4, 2, 6, 4,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 0, 8, 1, 2, 9, 2, 4, 9, 2, 6, 4,-1,-1,-1,-1],
            [ 0, 2, 4, 4, 2, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 8, 3, 2, 8, 2, 4, 4, 2, 6,-1,-1,-1,-1,-1,-1,-1],
            [10, 4, 9,10, 6, 4,11, 2, 3,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 8, 2, 2, 8,11, 4, 9,10, 4,10, 6,-1,-1,-1,-1],
            [ 3,11, 2, 0, 1, 6, 0, 6, 4, 6, 1,10,-1,-1,-1,-1],
            [ 6, 4, 1, 6, 1,10, 4, 8, 1, 2, 1,11, 8,11, 1,-1],
            [ 9, 6, 4, 9, 3, 6, 9, 1, 3,11, 6, 3,-1,-1,-1,-1],
            [ 8,11, 1, 8, 1, 0,11, 6, 1, 9, 1, 4, 6, 4, 1,-1],
            [ 3,11, 6, 3, 6, 0, 0, 6, 4,-1,-1,-1,-1,-1,-1,-1],
            [ 6, 4, 8,11, 6, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 7,10, 6, 7, 8,10, 8, 9,10,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 7, 3, 0,10, 7, 0, 9,10, 6, 7,10,-1,-1,-1,-1],
            [10, 6, 7, 1,10, 7, 1, 7, 8, 1, 8, 0,-1,-1,-1,-1],
            [10, 6, 7,10, 7, 1, 1, 7, 3,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 2, 6, 1, 6, 8, 1, 8, 9, 8, 6, 7,-1,-1,-1,-1],
            [ 2, 6, 9, 2, 9, 1, 6, 7, 9, 0, 9, 3, 7, 3, 9,-1],
            [ 7, 8, 0, 7, 0, 6, 6, 0, 2,-1,-1,-1,-1,-1,-1,-1],
            [ 7, 3, 2, 6, 7, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 2, 3,11,10, 6, 8,10, 8, 9, 8, 6, 7,-1,-1,-1,-1],
            [ 2, 0, 7, 2, 7,11, 0, 9, 7, 6, 7,10, 9,10, 7,-1],
            [ 1, 8, 0, 1, 7, 8, 1,10, 7, 6, 7,10, 2, 3,11,-1],
            [11, 2, 1,11, 1, 7,10, 6, 1, 6, 7, 1,-1,-1,-1,-1],
            [ 8, 9, 6, 8, 6, 7, 9, 1, 6,11, 6, 3, 1, 3, 6,-1],
            [ 0, 9, 1,11, 6, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 7, 8, 0, 7, 0, 6, 3,11, 0,11, 6, 0,-1,-1,-1,-1],
            [ 7,11, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 7, 6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 0, 8,11, 7, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 1, 9,11, 7, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 8, 1, 9, 8, 3, 1,11, 7, 6,-1,-1,-1,-1,-1,-1,-1],
            [10, 1, 2, 6,11, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 2,10, 3, 0, 8, 6,11, 7,-1,-1,-1,-1,-1,-1,-1],
            [ 2, 9, 0, 2,10, 9, 6,11, 7,-1,-1,-1,-1,-1,-1,-1],
            [ 6,11, 7, 2,10, 3,10, 8, 3,10, 9, 8,-1,-1,-1,-1],
            [ 7, 2, 3, 6, 2, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 7, 0, 8, 7, 6, 0, 6, 2, 0,-1,-1,-1,-1,-1,-1,-1],
            [ 2, 7, 6, 2, 3, 7, 0, 1, 9,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 6, 2, 1, 8, 6, 1, 9, 8, 8, 7, 6,-1,-1,-1,-1],
            [10, 7, 6,10, 1, 7, 1, 3, 7,-1,-1,-1,-1,-1,-1,-1],
            [10, 7, 6, 1, 7,10, 1, 8, 7, 1, 0, 8,-1,-1,-1,-1],
            [ 0, 3, 7, 0, 7,10, 0,10, 9, 6,10, 7,-1,-1,-1,-1],
            [ 7, 6,10, 7,10, 8, 8,10, 9,-1,-1,-1,-1,-1,-1,-1],
            [ 6, 8, 4,11, 8, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 6,11, 3, 0, 6, 0, 4, 6,-1,-1,-1,-1,-1,-1,-1],
            [ 8, 6,11, 8, 4, 6, 9, 0, 1,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 4, 6, 9, 6, 3, 9, 3, 1,11, 3, 6,-1,-1,-1,-1],
            [ 6, 8, 4, 6,11, 8, 2,10, 1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 2,10, 3, 0,11, 0, 6,11, 0, 4, 6,-1,-1,-1,-1],
            [ 4,11, 8, 4, 6,11, 0, 2, 9, 2,10, 9,-1,-1,-1,-1],
            [10, 9, 3,10, 3, 2, 9, 4, 3,11, 3, 6, 4, 6, 3,-1],
            [ 8, 2, 3, 8, 4, 2, 4, 6, 2,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 4, 2, 4, 6, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 9, 0, 2, 3, 4, 2, 4, 6, 4, 3, 8,-1,-1,-1,-1],
            [ 1, 9, 4, 1, 4, 2, 2, 4, 6,-1,-1,-1,-1,-1,-1,-1],
            [ 8, 1, 3, 8, 6, 1, 8, 4, 6, 6,10, 1,-1,-1,-1,-1],
            [10, 1, 0,10, 0, 6, 6, 0, 4,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 6, 3, 4, 3, 8, 6,10, 3, 0, 3, 9,10, 9, 3,-1],
            [10, 9, 4, 6,10, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 9, 5, 7, 6,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 8, 3, 4, 9, 5,11, 7, 6,-1,-1,-1,-1,-1,-1,-1],
            [ 5, 0, 1, 5, 4, 0, 7, 6,11,-1,-1,-1,-1,-1,-1,-1],
            [11, 7, 6, 8, 3, 4, 3, 5, 4, 3, 1, 5,-1,-1,-1,-1],
            [ 9, 5, 4,10, 1, 2, 7, 6,11,-1,-1,-1,-1,-1,-1,-1],
            [ 6,11, 7, 1, 2,10, 0, 8, 3, 4, 9, 5,-1,-1,-1,-1],
            [ 7, 6,11, 5, 4,10, 4, 2,10, 4, 0, 2,-1,-1,-1,-1],
            [ 3, 4, 8, 3, 5, 4, 3, 2, 5,10, 5, 2,11, 7, 6,-1],
            [ 7, 2, 3, 7, 6, 2, 5, 4, 9,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 5, 4, 0, 8, 6, 0, 6, 2, 6, 8, 7,-1,-1,-1,-1],
            [ 3, 6, 2, 3, 7, 6, 1, 5, 0, 5, 4, 0,-1,-1,-1,-1],
            [ 6, 2, 8, 6, 8, 7, 2, 1, 8, 4, 8, 5, 1, 5, 8,-1],
            [ 9, 5, 4,10, 1, 6, 1, 7, 6, 1, 3, 7,-1,-1,-1,-1],
            [ 1, 6,10, 1, 7, 6, 1, 0, 7, 8, 7, 0, 9, 5, 4,-1],
            [ 4, 0,10, 4,10, 5, 0, 3,10, 6,10, 7, 3, 7,10,-1],
            [ 7, 6,10, 7,10, 8, 5, 4,10, 4, 8,10,-1,-1,-1,-1],
            [ 6, 9, 5, 6,11, 9,11, 8, 9,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 6,11, 0, 6, 3, 0, 5, 6, 0, 9, 5,-1,-1,-1,-1],
            [ 0,11, 8, 0, 5,11, 0, 1, 5, 5, 6,11,-1,-1,-1,-1],
            [ 6,11, 3, 6, 3, 5, 5, 3, 1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 2,10, 9, 5,11, 9,11, 8,11, 5, 6,-1,-1,-1,-1],
            [ 0,11, 3, 0, 6,11, 0, 9, 6, 5, 6, 9, 1, 2,10,-1],
            [11, 8, 5,11, 5, 6, 8, 0, 5,10, 5, 2, 0, 2, 5,-1],
            [ 6,11, 3, 6, 3, 5, 2,10, 3,10, 5, 3,-1,-1,-1,-1],
            [ 5, 8, 9, 5, 2, 8, 5, 6, 2, 3, 8, 2,-1,-1,-1,-1],
            [ 9, 5, 6, 9, 6, 0, 0, 6, 2,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 5, 8, 1, 8, 0, 5, 6, 8, 3, 8, 2, 6, 2, 8,-1],
            [ 1, 5, 6, 2, 1, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 3, 6, 1, 6,10, 3, 8, 6, 5, 6, 9, 8, 9, 6,-1],
            [10, 1, 0,10, 0, 6, 9, 5, 0, 5, 6, 0,-1,-1,-1,-1],
            [ 0, 3, 8, 5, 6,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [10, 5, 6,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [11, 5,10, 7, 5,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [11, 5,10,11, 7, 5, 8, 3, 0,-1,-1,-1,-1,-1,-1,-1],
            [ 5,11, 7, 5,10,11, 1, 9, 0,-1,-1,-1,-1,-1,-1,-1],
            [10, 7, 5,10,11, 7, 9, 8, 1, 8, 3, 1,-1,-1,-1,-1],
            [11, 1, 2,11, 7, 1, 7, 5, 1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 8, 3, 1, 2, 7, 1, 7, 5, 7, 2,11,-1,-1,-1,-1],
            [ 9, 7, 5, 9, 2, 7, 9, 0, 2, 2,11, 7,-1,-1,-1,-1],
            [ 7, 5, 2, 7, 2,11, 5, 9, 2, 3, 2, 8, 9, 8, 2,-1],
            [ 2, 5,10, 2, 3, 5, 3, 7, 5,-1,-1,-1,-1,-1,-1,-1],
            [ 8, 2, 0, 8, 5, 2, 8, 7, 5,10, 2, 5,-1,-1,-1,-1],
            [ 9, 0, 1, 5,10, 3, 5, 3, 7, 3,10, 2,-1,-1,-1,-1],
            [ 9, 8, 2, 9, 2, 1, 8, 7, 2,10, 2, 5, 7, 5, 2,-1],
            [ 1, 3, 5, 3, 7, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 8, 7, 0, 7, 1, 1, 7, 5,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 0, 3, 9, 3, 5, 5, 3, 7,-1,-1,-1,-1,-1,-1,-1],
            [ 9, 8, 7, 5, 9, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 5, 8, 4, 5,10, 8,10,11, 8,-1,-1,-1,-1,-1,-1,-1],
            [ 5, 0, 4, 5,11, 0, 5,10,11,11, 3, 0,-1,-1,-1,-1],
            [ 0, 1, 9, 8, 4,10, 8,10,11,10, 4, 5,-1,-1,-1,-1],
            [10,11, 4,10, 4, 5,11, 3, 4, 9, 4, 1, 3, 1, 4,-1],
            [ 2, 5, 1, 2, 8, 5, 2,11, 8, 4, 5, 8,-1,-1,-1,-1],
            [ 0, 4,11, 0,11, 3, 4, 5,11, 2,11, 1, 5, 1,11,-1],
            [ 0, 2, 5, 0, 5, 9, 2,11, 5, 4, 5, 8,11, 8, 5,-1],
            [ 9, 4, 5, 2,11, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 2, 5,10, 3, 5, 2, 3, 4, 5, 3, 8, 4,-1,-1,-1,-1],
            [ 5,10, 2, 5, 2, 4, 4, 2, 0,-1,-1,-1,-1,-1,-1,-1],
            [ 3,10, 2, 3, 5,10, 3, 8, 5, 4, 5, 8, 0, 1, 9,-1],
            [ 5,10, 2, 5, 2, 4, 1, 9, 2, 9, 4, 2,-1,-1,-1,-1],
            [ 8, 4, 5, 8, 5, 3, 3, 5, 1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 4, 5, 1, 0, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 8, 4, 5, 8, 5, 3, 9, 0, 5, 0, 3, 5,-1,-1,-1,-1],
            [ 9, 4, 5,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 4,11, 7, 4, 9,11, 9,10,11,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 8, 3, 4, 9, 7, 9,11, 7, 9,10,11,-1,-1,-1,-1],
            [ 1,10,11, 1,11, 4, 1, 4, 0, 7, 4,11,-1,-1,-1,-1],
            [ 3, 1, 4, 3, 4, 8, 1,10, 4, 7, 4,11,10,11, 4,-1],
            [ 4,11, 7, 9,11, 4, 9, 2,11, 9, 1, 2,-1,-1,-1,-1],
            [ 9, 7, 4, 9,11, 7, 9, 1,11, 2,11, 1, 0, 8, 3,-1],
            [11, 7, 4,11, 4, 2, 2, 4, 0,-1,-1,-1,-1,-1,-1,-1],
            [11, 7, 4,11, 4, 2, 8, 3, 4, 3, 2, 4,-1,-1,-1,-1],
            [ 2, 9,10, 2, 7, 9, 2, 3, 7, 7, 4, 9,-1,-1,-1,-1],
            [ 9,10, 7, 9, 7, 4,10, 2, 7, 8, 7, 0, 2, 0, 7,-1],
            [ 3, 7,10, 3,10, 2, 7, 4,10, 1,10, 0, 4, 0,10,-1],
            [ 1,10, 2, 8, 7, 4,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 9, 1, 4, 1, 7, 7, 1, 3,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 9, 1, 4, 1, 7, 0, 8, 1, 8, 7, 1,-1,-1,-1,-1],
            [ 4, 0, 3, 7, 4, 3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 4, 8, 7,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 9,10, 8,10,11, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 0, 9, 3, 9,11,11, 9,10,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 1,10, 0,10, 8, 8,10,11,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 1,10,11, 3,10,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 2,11, 1,11, 9, 9,11, 8,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 0, 9, 3, 9,11, 1, 2, 9, 2,11, 9,-1,-1,-1,-1],
            [ 0, 2,11, 8, 0,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 3, 2,11,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 2, 3, 8, 2, 8,10,10, 8, 9,-1,-1,-1,-1,-1,-1,-1],
            [ 9,10, 2, 0, 9, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 2, 3, 8, 2, 8,10, 0, 1, 8, 1,10, 8,-1,-1,-1,-1],
            [ 1,10, 2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 1, 3, 8, 9, 1, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 9, 1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [ 0, 3, 8,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
            [-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],
        ];

        // Vertex interpolation helper
        let vertex_interp = |p1: [f32; 3], p2: [f32; 3], val1: f32, val2: f32| -> [f32; 3] {
            let eps = 1.0e-5;
            if (val1 - iso).abs() < eps {
                return p1;
            }
            if (val2 - iso).abs() < eps {
                return p2;
            }
            if (val1 - val2).abs() < eps {
                return p1;
            }
            let mu = (iso - val1) / (val2 - val1);
            [
                p1[0] + mu * (p2[0] - p1[0]),
                p1[1] + mu * (p2[1] - p1[1]),
                p1[2] + mu * (p2[2] - p1[2]),
            ]
        };

        let mut vertices: Vec<Vertex> = Vec::new();
        let max_verts = (max_triangles as usize) * 3;

        // Iterate over all voxel cells
        for iz in 0..vz.saturating_sub(1) {
            for iy in 0..vy.saturating_sub(1) {
                for ix in 0..vx.saturating_sub(1) {
                    // Get TSDF values at 8 corners. A cell with any
                    // unobserved corner is skipped: meshing against the
                    // zero-weight placeholder emitted a phantom back surface
                    // wherever the observed band behind a wall met the
                    // never-observed voxels further behind it.
                    let mut corners = [0.0f32; 8];
                    let mut observed = true;
                    for (ci, &(dx, dy, dz)) in corner_offsets.iter().enumerate() {
                        match get_tsdf(ix + dx, iy + dy, iz + dz) {
                            Some(t) => corners[ci] = t,
                            None => {
                                observed = false;
                                break;
                            }
                        }
                    }
                    if !observed {
                        continue;
                    }

                    // Determine cube index
                    let mut cube_index: usize = 0;
                    for (i, &corner) in corners.iter().enumerate() {
                        if corner < iso {
                            cube_index |= 1 << i;
                        }
                    }

                    // Skip if no surface in this cell
                    if mc_edge_table[cube_index] == 0 {
                        continue;
                    }

                    // World-space positions of the 8 corners: voxel centres,
                    // `(i + 0.5) * vs`, which is where `tsdf_integrate`
                    // evaluated the distances. `i * vs` shifted every vertex
                    // half a voxel toward the origin.
                    let positions: [[f32; 3]; 8] = core::array::from_fn(|i| {
                        let (dx, dy, dz) = corner_offsets[i];
                        [
                            ((ix + dx) as f32 + 0.5) * vs,
                            ((iy + dy) as f32 + 0.5) * vs,
                            ((iz + dz) as f32 + 0.5) * vs,
                        ]
                    });

                    // Compute interpolated vertices on intersected edges
                    let edge_bits = mc_edge_table[cube_index];
                    let mut vert_list = [[0.0f32; 3]; 12];

                    for edge in 0..12 {
                        if edge_bits & (1 << edge) != 0 {
                            let [c0, c1] = edge_vertices[edge];
                            vert_list[edge] = vertex_interp(
                                positions[c0],
                                positions[c1],
                                corners[c0],
                                corners[c1],
                            );
                        }
                    }

                    // Build triangles from the triangle table
                    let row = &tri_table[cube_index];
                    let mut ti = 0;
                    while ti < 16 {
                        if row[ti] < 0 {
                            break;
                        }

                        let v0 = vert_list[row[ti] as usize];
                        let v1 = vert_list[row[ti + 1] as usize];
                        let v2 = vert_list[row[ti + 2] as usize];

                        // Compute face normal from cross product
                        let edge_a = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                        let edge_b = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
                        let nx = edge_a[1] * edge_b[2] - edge_a[2] * edge_b[1];
                        let ny = edge_a[2] * edge_b[0] - edge_a[0] * edge_b[2];
                        let nz = edge_a[0] * edge_b[1] - edge_a[1] * edge_b[0];
                        let n_len = (nx * nx + ny * ny + nz * nz).sqrt();
                        let (nx, ny, nz) = if n_len > 1.0e-10 {
                            (nx / n_len, ny / n_len, nz / n_len)
                        } else {
                            (0.0, 0.0, 1.0)
                        };
                        let norm = [nx, ny, nz, 0.0];

                        // Emit 3 vertices for this triangle
                        for pos in &[v0, v1, v2] {
                            if vertices.len() >= max_verts {
                                return Ok(vertices);
                            }
                            vertices.push(Vertex::new([pos[0], pos[1], pos[2], 1.0], norm));
                        }

                        ti += 3;
                    }
                }
            }
        }

        Ok(vertices)
    }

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
    ) -> Result<Vec<[T; 2]>> {
        // Each pyramid level is one plane: `cv::calcOpticalFlowPyrLK` sums a
        // colour image's channels jointly, which is not implemented here.
        for level in prev_pyramid.iter().chain(next_pyramid) {
            crate::context::require_single_channel("optical_flow_lk", &level.shape)?;
        }
        if prev_pyramid.is_empty() || next_pyramid.is_empty() {
            return Err(crate::Error::InvalidInput(
                "Optical flow requires non-empty pyramids".into(),
            ));
        }

        if prev_pyramid.len() != next_pyramid.len() {
            return Err(crate::Error::InvalidInput(
                "Previous and next pyramids must have the same number of levels".into(),
            ));
        }

        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // Pyramidal Lucas-Kanade in Bouguet's formulation, the algorithm
            // behind OpenCV's `calcOpticalFlowPyrLK`:
            //
            // * at level L the feature sits at `p / 2^L`; the template window of
            //   `prev` (intensity and gradients) is sampled bilinearly around that
            //   point - the feature itself, never the running estimate;
            // * `next` is sampled bilinearly at `p / 2^L + g + v`, where `g` is the
            //   guess carried down from the coarser level and `v` the in-level
            //   residual flow; each solve updates `v` only;
            // * the guess is propagated as `g = 2 (g + v)`.
            //
            // The previous version anchored an integer window at `round(u)` and
            // sampled `next` at an *integer* offset `round(u) - anchor` while
            // adding the solve to the fractional `u`, so the sub-pixel part was
            // counted twice. A smooth image shifted by 2.3 px (window 21) came
            // back as dx 2.155, 2.459, 2.763, 2.362, 1.864, 1.877 after 1, 2, 3,
            // 5, 10, 20 iterations. At finer levels it also centred the template
            // on the doubled tracked position rather than on the feature.
            let levels = prev_pyramid.len();

            struct Level<'a> {
                w: usize,
                h: usize,
                prev: &'a [f32],
                next: &'a [f32],
                gx: Vec<f32>,
                gy: Vec<f32>,
            }

            let mut pyr: Vec<Level<'_>> = Vec::with_capacity(levels);
            for level in 0..levels {
                let prev = &prev_pyramid[level];
                let next = &next_pyramid[level];
                let (h, w) = prev.shape.hw();
                if next.shape.hw() != (h, w) || w == 0 || h == 0 {
                    return Err(crate::Error::InvalidInput(format!(
                        "optical_flow_lk: level {level} has prev {}x{} but next {}x{}",
                        w,
                        h,
                        next.shape.hw().1,
                        next.shape.hw().0
                    )));
                }
                let prev_data: &[f32] = bytemuck::cast_slice(
                    prev.storage
                        .as_slice()
                        .ok_or_else(|| crate::Error::MemoryError("Prev not on CPU".into()))?,
                );
                let next_data: &[f32] = bytemuck::cast_slice(
                    next.storage
                        .as_slice()
                        .ok_or_else(|| crate::Error::MemoryError("Next not on CPU".into()))?,
                );
                if prev_data.len() < w * h || next_data.len() < w * h {
                    return Err(crate::Error::InvalidInput(format!(
                        "optical_flow_lk: level {level} storage is smaller than {w}x{h}"
                    )));
                }

                // Central-difference gradients of `prev`, computed once per level
                // and sampled bilinearly at the template's sub-pixel positions.
                let mut gx = vec![0.0f32; w * h];
                let mut gy = vec![0.0f32; w * h];
                gx.par_chunks_mut(w)
                    .zip(gy.par_chunks_mut(w))
                    .enumerate()
                    .for_each(|(y, (rx, ry))| {
                        let y = y as i32;
                        for x in 0..w as i32 {
                            rx[x as usize] = (utils::get_pixel_cpu(prev_data, w, h, x + 1, y)
                                - utils::get_pixel_cpu(prev_data, w, h, x - 1, y))
                                * 0.5;
                            ry[x as usize] = (utils::get_pixel_cpu(prev_data, w, h, x, y + 1)
                                - utils::get_pixel_cpu(prev_data, w, h, x, y - 1))
                                * 0.5;
                        }
                    });
                pyr.push(Level {
                    w,
                    h,
                    prev: prev_data,
                    next: next_data,
                    gx,
                    gy,
                });
            }

            // Bilinear sample with replicated border.
            fn bilinear(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
                let x = x.clamp(0.0, (w - 1) as f32);
                let y = y.clamp(0.0, (h - 1) as f32);
                let x0 = (x.floor() as usize).min(w - 1);
                let y0 = (y.floor() as usize).min(h - 1);
                let x1 = (x0 + 1).min(w - 1);
                let y1 = (y0 + 1).min(h - 1);
                let ax = x - x0 as f32;
                let ay = y - y0 as f32;
                let top = img[y0 * w + x0] * (1.0 - ax) + img[y0 * w + x1] * ax;
                let bot = img[y1 * w + x0] * (1.0 - ax) + img[y1 * w + x1] * ax;
                top * (1.0 - ay) + bot * ay
            }

            let half_win = (window_size / 2) as i32;
            // OpenCV's default termination: 0.01 px step.
            const EPS2: f64 = 1e-4;

            // Residual flow `v` at one level for the feature at `(px, py)` with the
            // carried guess `g`. Zero when the template does not fit or is
            // untextured, so the guess passes through unchanged.
            let track_level = |lv: &Level<'_>, px: f32, py: f32, g: [f32; 2]| -> Option<[f32; 2]> {
                let (w, h) = (lv.w, lv.h);
                let hw = half_win as f32;
                if !(px - hw >= 0.0
                    && px + hw <= (w - 1) as f32
                    && py - hw >= 0.0
                    && py + hw <= (h - 1) as f32)
                {
                    return None;
                }

                let n = (2 * half_win + 1) as usize;
                let mut tmpl = Vec::with_capacity(n * n);
                let (mut a11, mut a12, mut a22) = (0.0f64, 0.0f64, 0.0f64);
                for dy in -half_win..=half_win {
                    for dx in -half_win..=half_win {
                        let sx = px + dx as f32;
                        let sy = py + dy as f32;
                        let i0 = bilinear(lv.prev, w, h, sx, sy);
                        let ix = bilinear(&lv.gx, w, h, sx, sy) as f64;
                        let iy = bilinear(&lv.gy, w, h, sx, sy) as f64;
                        a11 += ix * ix;
                        a12 += ix * iy;
                        a22 += iy * iy;
                        tmpl.push((i0, ix, iy));
                    }
                }
                let det = a11 * a22 - a12 * a12;
                let tr = a11 + a22;
                let min_eig = 0.5 * (tr - ((a11 - a22).powi(2) + 4.0 * a12 * a12).sqrt());
                // Video's pyramidal LK drops the track when the window does not
                // fit or `min_eig < 1e-4`. A relative `1e-6 * trace` floor keeps
                // an aperture-limited window, and returning a zero residual
                // reports the original point as a successful stationary track.
                if !det.is_finite() || !min_eig.is_finite() || det <= 0.0 || min_eig < 1e-4 {
                    return None;
                }
                let inv_det = 1.0 / det;

                let mut v = [0.0f64; 2];
                let mut prev_delta = [0.0f64; 2];
                for j in 0..max_iters {
                    let cx = px as f64 + g[0] as f64 + v[0];
                    let cy = py as f64 + g[1] as f64 + v[1];
                    // Stop once the window centre leaves the frame.
                    if !(cx.is_finite()
                        && cy.is_finite()
                        && cx >= 0.0
                        && cx <= (w - 1) as f64
                        && cy >= 0.0
                        && cy <= (h - 1) as f64)
                    {
                        break;
                    }
                    let (mut b1, mut b2) = (0.0f64, 0.0f64);
                    let mut k = 0;
                    for dy in -half_win..=half_win {
                        for dx in -half_win..=half_win {
                            let j1 = bilinear(
                                lv.next,
                                w,
                                h,
                                (cx + dx as f64) as f32,
                                (cy + dy as f64) as f32,
                            );
                            let (i0, ix, iy) = tmpl[k];
                            let it = (j1 - i0) as f64;
                            b1 += it * ix;
                            b2 += it * iy;
                            k += 1;
                        }
                    }
                    // delta = -G^{-1} b
                    let delta = [
                        (a12 * b2 - a22 * b1) * inv_det,
                        (a12 * b1 - a11 * b2) * inv_det,
                    ];
                    if !(delta[0].is_finite() && delta[1].is_finite()) {
                        break;
                    }
                    v[0] += delta[0];
                    v[1] += delta[1];
                    if delta[0] * delta[0] + delta[1] * delta[1] <= EPS2 {
                        break;
                    }
                    // OpenCV's oscillation guard: a step that undoes the previous
                    // one means the minimum lies between them.
                    if j > 0
                        && (delta[0] + prev_delta[0]).abs() < 0.01
                        && (delta[1] + prev_delta[1]).abs() < 0.01
                    {
                        v[0] -= 0.5 * delta[0];
                        v[1] -= 0.5 * delta[1];
                        break;
                    }
                    prev_delta = delta;
                }
                Some([v[0] as f32, v[1] as f32])
            };

            let results: Vec<[T; 2]> = points
                .par_iter()
                .map(|&pt| {
                    let p0: [f32; 2] = bytemuck::cast_slice(&[pt])[0];
                    let mut g = [0.0f32; 2];
                    let mut rejected = false;
                    for level in (0..levels).rev() {
                        let s = 1.0 / (1u32 << level) as f32;
                        match track_level(&pyr[level], p0[0] * s, p0[1] * s, g) {
                            Some(v) => {
                                g = [g[0] + v[0], g[1] + v[1]];
                            }
                            None if level == 0 => rejected = true,
                            None => {}
                        }
                        if level > 0 {
                            g = [2.0 * g[0], 2.0 * g[1]];
                        }
                    }
                    // NaN is the "no track" status this `Vec<[T; 2]>` API can
                    // carry. A finite copy of the input point is a success.
                    let out = if rejected {
                        [f32::NAN, f32::NAN]
                    } else {
                        [p0[0] + g[0], p0[1] + g[1]]
                    };
                    bytemuck::cast_slice(&[out])[0]
                })
                .collect();

            Ok(results)
        } else {
            Err(crate::Error::NotSupported(
                "optical_flow_lk currently only supports f32 on CPU".into(),
            ))
        }
    }

    fn dense_icp_step<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        source_depth: &Tensor<T, S>,
        target_data: &Tensor<T, S>,
        intrinsics: &[T; 4],
        initial_guess: &nalgebra::Matrix4<T>,
        max_dist: T,
        max_angle: T,
    ) -> Result<(nalgebra::Matrix6<T>, nalgebra::Vector6<T>)> {
        let src_depth = source_depth
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Source depth not on CPU".into()))?;
        let tgt_data = target_data
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Target data not on CPU".into()))?;

        // No pixels, no correspondences: a zero system. A depth plane with no
        // channels has no pixels either, although its size is not zero.
        if source_depth.shape.len() == 0 || target_data.shape.len() == 0 {
            return Ok((nalgebra::Matrix6::zeros(), nalgebra::Vector6::zeros()));
        }

        let (src_h, src_w) = source_depth.shape.hw();

        // target_data is expected to be (h, w) with 7 channels: depth, vx, vy, vz, nx, ny, nz
        // or alternatively (h, w*7) — we handle both via total element count
        let tgt_h = target_data.shape.height;
        let tgt_w = target_data.shape.width;
        let tgt_channels = target_data.shape.channels;
        let tgt_stride = tgt_w * tgt_channels; // elements per row in target

        let fx = intrinsics[0].to_f32();
        let fy = intrinsics[1].to_f32();
        let cx = intrinsics[2].to_f32();
        let cy = intrinsics[3].to_f32();
        let fx_inv = 1.0 / fx;
        let fy_inv = 1.0 / fy;

        let max_dist_f = max_dist.to_f32();
        let max_angle_f = max_angle.to_f32();
        let cos_max_angle = max_angle_f.cos();

        // Convert initial_guess to f32
        let mut tf = [[0.0f32; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                tf[i][j] = initial_guess[(i, j)].to_f32();
            }
        }

        // Parallel accumulation using fold + reduce
        let (jtj_upper, jtr_acc) = (0..src_h)
            .into_par_iter()
            .fold(
                || ([0.0f32; 21], [0.0f32; 6]),
                |(mut jtj_upper, mut jtr), y| {
                    for x in 0..src_w {
                        let d_src = src_depth[y * src_w + x].to_f32();
                        if d_src <= 0.0 || !d_src.is_finite() {
                            continue;
                        }

                        // Back-project source pixel to 3D
                        let sx = d_src * (x as f32 - cx) * fx_inv;
                        let sy = d_src * (y as f32 - cy) * fy_inv;
                        let sz = d_src;

                        // Transform source point
                        let tx = tf[0][0] * sx + tf[0][1] * sy + tf[0][2] * sz + tf[0][3];
                        let ty_p = tf[1][0] * sx + tf[1][1] * sy + tf[1][2] * sz + tf[1][3];
                        let tz = tf[2][0] * sx + tf[2][1] * sy + tf[2][2] * sz + tf[2][3];

                        if tz <= 0.0 {
                            continue;
                        }

                        // Project transformed point into target image
                        let u = tx * fx / tz + cx;
                        let v = ty_p * fy / tz + cy;
                        let iu = u.round() as i32;
                        let iv = v.round() as i32;

                        if iu < 0 || iu >= tgt_w as i32 || iv < 0 || iv >= tgt_h as i32 {
                            continue;
                        }

                        // Read target vertex and normal
                        // Layout: 7 channels per pixel [depth, vx, vy, vz, nx, ny, nz]
                        let tgt_base = iv as usize * tgt_stride + iu as usize * tgt_channels;
                        if tgt_base + 6 >= tgt_data.len() {
                            continue;
                        }

                        let tgt_d = tgt_data[tgt_base].to_f32();
                        if tgt_d <= 0.0 || !tgt_d.is_finite() {
                            continue;
                        }

                        let tgt_vx = tgt_data[tgt_base + 1].to_f32();
                        let tgt_vy = tgt_data[tgt_base + 2].to_f32();
                        let tgt_vz = tgt_data[tgt_base + 3].to_f32();
                        let nx = tgt_data[tgt_base + 4].to_f32();
                        let ny = tgt_data[tgt_base + 5].to_f32();
                        let nz = tgt_data[tgt_base + 6].to_f32();

                        let n_len = (nx * nx + ny * ny + nz * nz).sqrt();
                        if n_len < 1e-6 {
                            continue;
                        }

                        // Distance check
                        let dx = tx - tgt_vx;
                        let dy = ty_p - tgt_vy;
                        let dz = tz - tgt_vz;
                        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                        if dist > max_dist_f {
                            continue;
                        }

                        // Normal angle check: dot product between transform's Z-axis and target normal
                        let rz_x = tf[0][2];
                        let rz_y = tf[1][2];
                        let rz_z = tf[2][2];
                        let cos_angle = (rz_x * nx + rz_y * ny + rz_z * nz).abs() / n_len;
                        if cos_angle < cos_max_angle {
                            continue;
                        }

                        // Point-to-plane residual: (p_transformed - p_target) . n
                        let residual = dx * nx + dy * ny + dz * nz;

                        // Jacobian for point-to-plane ICP (rotation, translation)
                        // J = [n^T, (p_transformed x n)^T]
                        // where rotation part uses cross product of transformed point with normal
                        let cross_x = ty_p * nz - tz * ny;
                        let cross_y = tz * nx - tx * nz;
                        let cross_z = tx * ny - ty_p * nx;

                        let j = [nx, ny, nz, cross_x, cross_y, cross_z];

                        // Accumulate upper triangle of JtJ
                        let mut idx = 0;
                        for row in 0..6 {
                            for col in row..6 {
                                jtj_upper[idx] += j[row] * j[col];
                                idx += 1;
                            }
                        }
                        // Accumulate Jtr
                        for row in 0..6 {
                            jtr[row] += j[row] * residual;
                        }
                    }

                    (jtj_upper, jtr)
                },
            )
            .reduce(
                || ([0.0f32; 21], [0.0f32; 6]),
                |(mut a_jtj, mut a_jtr), (b_jtj, b_jtr)| {
                    for i in 0..21 {
                        a_jtj[i] += b_jtj[i];
                    }
                    for i in 0..6 {
                        a_jtr[i] += b_jtr[i];
                    }
                    (a_jtj, a_jtr)
                },
            );

        // Convert to nalgebra types
        let mut jtj = nalgebra::Matrix6::<T>::zeros();
        let mut idx = 0;
        for row in 0..6 {
            for col in row..6 {
                let v = T::from_f32(jtj_upper[idx]);
                jtj[(row, col)] = v;
                jtj[(col, row)] = v;
                idx += 1;
            }
        }

        let mut jtr_out = nalgebra::Vector6::<T>::zeros();
        for i in 0..6 {
            jtr_out[i] = T::from_f32(jtr_acc[i]);
        }

        Ok((jtj, jtr_out))
    }

    #[allow(clippy::needless_range_loop)]
    fn cvt_color<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        code: ColorConversion,
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        let c = input.shape.channels;

        match code {
            ColorConversion::RgbToGray | ColorConversion::BgrToGray => {
                if c != 3 {
                    return Err(crate::Error::InvalidInput(
                        "RgbToGray requires 3 channels".into(),
                    ));
                }
                if h * w == 0 {
                    return zeros_tensor(TensorShape::new(1, h, w), input.dtype);
                }
                let mut output_storage =
                    S::new(h * w, T::ZERO).map_err(crate::Error::MemoryError)?;
                let dst = output_storage
                    .as_mut_slice()
                    .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

                let wr = T::from_f32(0.299);
                let wg = T::from_f32(0.587);
                let wb = T::from_f32(0.114);

                let plane = h * w;
                dst.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
                    for x in 0..w {
                        let i = y * w + x;
                        // Planar CHW: plane 0, 1, 2 are R, G, B (or B, G, R).
                        let (r, g, b) = if code == ColorConversion::RgbToGray {
                            (src[i], src[plane + i], src[2 * plane + i])
                        } else {
                            (src[2 * plane + i], src[plane + i], src[i])
                        };
                        row_out[x] = wr * r + wg * g + wb * b;
                    }
                });

                Ok(Tensor {
                    storage: output_storage,
                    shape: TensorShape::new(1, h, w),
                    dtype: input.dtype,
                    _phantom: std::marker::PhantomData,
                })
            }
            ColorConversion::GrayToRgb => {
                if c != 1 {
                    return Err(crate::Error::InvalidInput(
                        "GrayToRgb requires 1 channel".into(),
                    ));
                }
                if h * w == 0 {
                    return zeros_tensor(TensorShape::new(3, h, w), input.dtype);
                }
                let mut output_storage =
                    S::new(h * w * 3, T::ZERO).map_err(crate::Error::MemoryError)?;
                let dst = output_storage
                    .as_mut_slice()
                    .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

                // Three identical CHW planes.
                dst.par_chunks_mut(w)
                    .enumerate()
                    .for_each(|(row_idx, row_out)| {
                        let y = row_idx % h;
                        row_out.copy_from_slice(&src[y * w..(y + 1) * w]);
                    });

                Ok(Tensor {
                    storage: output_storage,
                    shape: TensorShape::new(3, h, w),
                    dtype: input.dtype,
                    _phantom: std::marker::PhantomData,
                })
            }
        }
    }

    /// Bilinear resize of a planar CHW tensor; see `cpu::bilinear`.
    ///
    /// A zero target size (or zero channels) returns an empty tensor of the
    /// target shape. An empty source with a non-empty target has nothing to
    /// sample and is `InvalidInput`, as `cv::resize` asserts `!ssize.empty()`
    /// and as `warp` does for the same case; it used to return zeros of the
    /// target shape.
    fn resize<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        new_shape: (usize, usize),
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        let c = input.shape.channels;
        let (nw, nh) = new_shape;
        let out_shape = TensorShape::new(c, nh, nw);
        let out_len = out_shape
            .checked_len()
            .ok_or_else(|| crate::Error::InvalidInput("Resize target size overflows".into()))?;
        if src.len() < input.shape.len() {
            return Err(crate::Error::InvalidInput(
                "Resize input storage is smaller than its shape".into(),
            ));
        }
        if out_len == 0 {
            return zeros_tensor(out_shape, input.dtype);
        }
        if input.shape.len() == 0 {
            return Err(crate::Error::InvalidInput(format!(
                "resize: the source {:?} is empty and the target {nw}x{nh} is not",
                input.shape
            )));
        }

        let mut output_storage = S::new(out_len, T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;
        crate::cpu::bilinear::resize_bilinear_planar(src, dst, c, (h, w), (nh, nw));

        Ok(Tensor {
            storage: output_storage,
            shape: out_shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn bilateral_filter<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        d: i32,
        sigma_color: T,
        sigma_space: T,
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        let c = input.shape.channels;
        if c != 1 {
            return Err(crate::Error::NotSupported(
                "Bilateral filter currently only for grayscale".into(),
            ));
        }
        // An empty image filters to an empty image.
        if h * w == 0 {
            return zeros_tensor(input.shape, input.dtype);
        }

        let mut output_storage = S::new(h * w, T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        // OpenCV returns a copy for a sigma that is not positive. NaN is
        // treated the same way.
        if !(sigma_color > T::ZERO && sigma_space > T::ZERO) {
            dst.copy_from_slice(&src[..h * w]);
            return Ok(Tensor {
                storage: output_storage,
                shape: input.shape,
                dtype: input.dtype,
                _phantom: std::marker::PhantomData,
            });
        }

        let radius = crate::context::bilateral_radius(d, sigma_space.to_f32());
        let color_coeff = T::from_f32(-0.5) / (sigma_color * sigma_color);
        let space_coeff = T::from_f32(-0.5) / (sigma_space * sigma_space);
        // The disc of offsets, in OpenCV's raster order, each with its spatial
        // factor. Rows and columns are offset by `radius` so they index the
        // border tables below. Integer intensity
        // gaps reuse the same `d² * color_coeff` product. The exp stays
        // `exp(space_term + range_term)`: `exp(a) * exp(b)` is a different
        // f32 and would change output bytes.
        let mut dist_sqs = Vec::new();
        let mut taps = Vec::new();
        for (jy, j) in (-radius..=radius).enumerate() {
            for (ix, i) in (-radius..=radius).enumerate() {
                let dist_sq = i * i + j * j;
                if dist_sq <= radius * radius {
                    taps.push((jy, ix, dist_sq));
                    dist_sqs.push(dist_sq);
                }
            }
        }
        // Taps at the same distance share a spatial factor: the index into
        // `space_terms` replaces the squared distance.
        dist_sqs.sort_unstable();
        dist_sqs.dedup();
        let space_terms: Vec<T> = dist_sqs
            .iter()
            .map(|&d2| T::from_f32(d2 as f32) * space_coeff)
            .collect();
        let taps: Vec<(usize, usize, usize)> = taps
            .into_iter()
            .map(|(jy, ix, d2)| (jy, ix, dist_sqs.partition_point(|&v| v < d2)))
            .collect();
        // Source index of each coordinate in `-radius..len + radius`, under
        // OpenCV's default border (reflect-101).
        let border = |len: usize| -> Vec<usize> {
            (-(radius as isize)..len as isize + radius as isize)
                .filter_map(|p| {
                    crate::cpu::border::map_border_coord_1d::<T>(
                        p,
                        len,
                        &crate::context::BorderMode::Reflect101,
                    )
                })
                .collect()
        };
        let (rows, cols) = (border(h), border(w));
        let mut range_term = [T::ZERO; 256];
        for gap in 0..256 {
            range_term[gap] = T::from_f32((gap * gap) as f32) * color_coeff;
        }

        // On an integer-valued image (the usual u8-derived input) a weight
        // depends only on the distance and a gap in 0..=255, so each `exp` is
        // evaluated once: `weights[distance * 256 + gap]`. Filling the table
        // pays off from about 8 taps per entry.
        let int_gap = |gap: f32| -> Option<usize> {
            // A NaN or infinite gap fails the round trip.
            let i = gap as i32;
            (i <= 255 && i as f32 == gap).then_some(i as usize)
        };
        let entries = space_terms.len() * 256;
        let weights: Option<Vec<T>> = ((h * w).saturating_mul(taps.len()) >= 8 * entries
            && src.iter().all(|v| {
                let v = Float::to_f32(*v);
                v == v.trunc()
            }))
        .then(|| {
            space_terms
                .iter()
                .flat_map(|&space| range_term.iter().map(move |&range| (space + range).exp()))
                .collect()
        });

        dst.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
            let tap_rows: Vec<&[T]> = (0..=2 * radius as usize)
                .map(|jy| &src[rows[y + jy] * w..][..w])
                .collect();
            for x in 0..w {
                let center_val = src[y * w + x];
                let mut sum = T::ZERO;
                let mut norm = T::ZERO;

                for &(jy, ix, space) in &taps {
                    let val = tap_rows[jy][cols[x + ix]];
                    let diff = val - center_val;
                    let weight = match (int_gap(diff.to_f32().abs()), &weights) {
                        (Some(gap), Some(weights)) => weights[space * 256 + gap],
                        (Some(gap), None) => (space_terms[space] + range_term[gap]).exp(),
                        (None, _) => (space_terms[space] + diff * diff * color_coeff).exp(),
                    };
                    sum += val * weight;
                    norm += weight;
                }
                row_out[x] = sum / norm;
            }
        });

        Ok(Tensor {
            storage: output_storage,
            shape: input.shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn fast_detect<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        threshold: T,
        non_max_suppression: bool,
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        // The score map is one plane of the input's size, and only the first
        // plane was ever scored. A single-channel image is required, as on
        // the GPU and as `nms` and `canny` require: a multi-channel input got
        // a `(c, h, w)` shape over `h * w` scores, and a channel-less one 16
        // zeros labelled `(0, 4, 4)`.
        if input.shape.channels != 1 {
            return Err(crate::Error::InvalidInput(format!(
                "fast_detect expects a single-channel image, got {} channels",
                input.shape.channels
            )));
        }
        let mut output_storage = S::new(h * w, T::ZERO).map_err(crate::Error::MemoryError)?;
        // `h - 3` and `w - 3` are usize: for a dimension below 3 they wrap to a
        // huge value, the row guard never fires, and the loop reads past the end
        // of the source. A 1x1 or 2-pixel-wide frame - a degenerate crop, or a
        // failed decode - is enough to trigger it. The detector needs a 7px
        // border, so below that the correct answer is an all-zero response map
        // rather than an out-of-bounds read.
        if h < 7 || w < 7 {
            return Ok(Tensor {
                storage: output_storage,
                shape: input.shape,
                dtype: input.dtype,
                _phantom: std::marker::PhantomData,
            });
        }
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;
        dst.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
            if y < 3 || y >= h - 3 {
                return;
            }
            for x in 3..w - 3 {
                let p = src[y * w + x];
                let high = p + threshold;
                let low = p - threshold;

                // Full 16-pixel circle
                let offsets = [
                    (0, -3),
                    (1, -3),
                    (2, -2),
                    (3, -1),
                    (3, 0),
                    (3, 1),
                    (2, 2),
                    (1, 3),
                    (0, 3),
                    (-1, 3),
                    (-2, 2),
                    (-3, 1),
                    (-3, 0),
                    (-3, -1),
                    (-2, -2),
                    (-1, -3),
                ];

                let mut vals = [T::ZERO; 16];
                for (i, &(dx, dy)) in offsets.iter().enumerate() {
                    let nx = (x as i32 + dx).clamp(0, w as i32 - 1) as usize;
                    let ny = (y as i32 + dy).clamp(0, h as i32 - 1) as usize;
                    vals[i] = src[ny * w + nx];
                }

                if utils::has_9_contiguous_generic(&vals, high, low) {
                    let mut score = T::ZERO;
                    for &v in &vals {
                        let diff = if v > p { v - p } else { p - v };
                        score += diff;
                    }
                    row_out[x] = score / T::from_f32(16.0);
                }
            }
        });

        if non_max_suppression {
            // Non-max suppression (3x3 neighborhood)
            let scores = dst.to_vec();
            dst.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
                if y < 1 || y >= h - 1 {
                    return;
                }
                for x in 1..w - 1 {
                    let s = scores[y * w + x];
                    if s == T::ZERO {
                        continue;
                    }

                    let mut is_max = true;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let neighbor_s =
                                scores[((y as i32 + dy) as usize) * w + (x as i32 + dx) as usize];
                            if neighbor_s > s
                                || (neighbor_s == s && (dy > 0 || (dy == 0 && dx > 0)))
                            {
                                is_max = false;
                                break;
                            }
                        }
                        if !is_max {
                            break;
                        }
                    }

                    if !is_max {
                        row_out[x] = T::ZERO;
                    }
                }
            });
        }

        Ok(Tensor {
            storage: output_storage,
            shape: TensorShape::new(1, h, w),
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn gaussian_blur_with_border<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
        sigma: T,
        k_size: usize,
        border: BorderMode<T>,
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        let c = input.shape.channels;
        // An empty image blurs to an empty image.
        if input.shape.len() == 0 {
            return zeros_tensor(input.shape, input.dtype);
        }

        let mut output_storage = S::new(h * w * c, T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        let kernel = gaussian_kernel_1d(sigma, k_size);
        // One CHW plane at a time: index = c*(H*W) + y*W + x.
        let mut intermediate = vec![T::ZERO; w * h * c];
        separable::filter_rows(&src[..w * h * c], &mut intermediate, w, &kernel, border);
        let border = separable::after_rows(border, &kernel);
        separable::filter_columns(&intermediate, dst, w, h, &kernel, border);

        Ok(Tensor {
            storage: output_storage,
            shape: input.shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn pyramid_down<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
    ) -> Result<Tensor<T, S>> {
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        // OpenCV `pyrDown`: `((w + 1) / 2, (h + 1) / 2)`, 5-tap
        // `[1, 4, 6, 4, 1] / 256`, `BORDER_REFLECT_101`. A 3×3 image is 2×2.
        let nw = w.div_ceil(2);
        let nh = h.div_ceil(2);
        if w == 0 || h == 0 || nw == 0 || nh == 0 {
            return Err(crate::Error::InvalidInput(
                format!("Pyramid down requires a non-empty image, got {w}x{h}"),
            ));
        }
        let c = input.shape.channels;
        const K: [f32; 5] = [1.0, 4.0, 6.0, 4.0, 1.0];
        let mode = BorderMode::<T>::Reflect101;

        let mut output_storage = S::new(nh * nw * c, T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        dst.par_chunks_mut(nw * nh)
            .enumerate()
            .for_each(|(ch, plane_out)| {
                let src_plane = &src[ch * h * w..(ch + 1) * h * w];
                let mut rows = vec![0.0f32; h * nw];
                for y in 0..h {
                    for x in 0..nw {
                        let mut acc = 0.0f32;
                        for i in 0..5 {
                            let sx = border::map_border_coord_1d(
                                2 * x as isize + i as isize - 2,
                                w,
                                &mode,
                            )
                            .unwrap_or(0);
                            acc += K[i] * src_plane[y * w + sx].to_f32();
                        }
                        rows[y * nw + x] = acc;
                    }
                }
                for y in 0..nh {
                    for x in 0..nw {
                        let mut acc = 0.0f32;
                        for i in 0..5 {
                            let sy = border::map_border_coord_1d(
                                2 * y as isize + i as isize - 2,
                                h,
                                &mode,
                            )
                            .unwrap_or(0);
                            acc += K[i] * rows[sy * nw + x];
                        }
                        plane_out[y * nw + x] = T::from_f32(acc / 256.0);
                    }
                }
            });

        Ok(Tensor {
            storage: output_storage,
            shape: TensorShape::new(c, nh, nw),
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn subtract<
        T: Float + 'static + bytemuck::Pod + std::fmt::Debug,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        a: &Tensor<T, S>,
        b: &Tensor<T, S>,
    ) -> Result<Tensor<T, S>> {
        let src_a = a
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("A not on CPU".into()))?;
        let src_b = b
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("B not on CPU".into()))?;

        if a.shape.len() != b.shape.len() {
            return Err(crate::Error::InvalidInput(format!(
                "subtract: shape mismatch (A has {} elements, B has {})",
                a.shape.len(),
                b.shape.len()
            )));
        }

        let mut output_storage =
            S::new(a.shape.len(), T::zeroed()).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        // This requires T to support subtraction. Since we use Pod + Debug,
        // we might need to restrict T or use dynamic dispatch if needed.
        // For SIFT, T is usually f32.

        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            let a_f32: &[f32] = bytemuck::cast_slice(src_a);
            let b_f32: &[f32] = bytemuck::cast_slice(src_b);
            let dst_f32: &mut [f32] = bytemuck::cast_slice_mut(dst);

            dst_f32.par_iter_mut().enumerate().for_each(|(i, val)| {
                *val = a_f32[i] - b_f32[i];
            });
        } else if TypeId::of::<T>() == TypeId::of::<u8>() {
            let a_u8: &[u8] = bytemuck::cast_slice(src_a);
            let b_u8: &[u8] = bytemuck::cast_slice(src_b);
            let dst_u8: &mut [u8] = bytemuck::cast_slice_mut(dst);

            dst_u8.par_iter_mut().enumerate().for_each(|(i, val)| {
                *val = a_u8[i].saturating_sub(b_u8[i]);
            });
        } else {
            return Err(crate::Error::NotSupported(
                "Subtraction not implemented for this type".into(),
            ));
        }

        Ok(Tensor {
            storage: output_storage,
            shape: a.shape,
            dtype: a.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn match_descriptors<S: Storage<u8> + cv_core::StorageFactory<u8> + 'static>(
        &self,
        query: &Tensor<u8, S>,
        train: &Tensor<u8, S>,
        ratio_threshold: f32,
    ) -> Result<cv_core::Matches> {
        let q_slice = query
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Query not on CPU".into()))?;
        let t_slice = train
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Train not on CPU".into()))?;

        // No descriptors on either side (a set with no channels has none,
        // whatever its height): nothing to match.
        if query.shape.len() == 0 || train.shape.len() == 0 {
            return Ok(cv_core::Matches {
                matches: Vec::new(),
                mask: None,
            });
        }
        let q_len = query.shape.height;
        let t_len = train.shape.height;
        let d_size = query.shape.width; // Desc size in bytes
        if train.shape.width != d_size {
            return Err(crate::Error::InvalidInput(format!(
                "query descriptors have {d_size} bytes and train descriptors {}",
                train.shape.width
            )));
        }

        let matches: Vec<cv_core::FeatureMatch> = (0..q_len)
            .into_par_iter()
            .filter_map(|qi| {
                let q_desc = &q_slice[qi * d_size..(qi + 1) * d_size];
                let mut best_dist = u32::MAX;
                let mut second_best = u32::MAX;
                let mut best_idx = 0;

                for ti in 0..t_len {
                    let t_desc = &t_slice[ti * d_size..(ti + 1) * d_size];
                    let dist = utils::hamming_dist(q_desc, t_desc);

                    if dist < best_dist {
                        second_best = best_dist;
                        best_dist = dist;
                        best_idx = ti;
                    } else if dist < second_best {
                        second_best = dist;
                    }
                }

                // An empty train set leaves `best_dist` at its sentinel; with
                // `ratio >= 1` the test below passed (`MAX <= MAX`) and a match
                // to train index 0 - which does not exist - was fabricated.
                // A zero second-best distance is the ambiguous case (two train
                // descriptors at distance 0). `0 <= ratio * 0` would keep it.
                // One train descriptor leaves `second_best` at `u32::MAX` and
                // is not ambiguous.
                let ambiguous = second_best == 0;
                if best_dist != u32::MAX
                    && !ambiguous
                    && (second_best == u32::MAX
                        || best_dist as f32 <= ratio_threshold * second_best as f32)
                {
                    Some(cv_core::FeatureMatch::new(
                        qi as i32,
                        best_idx as i32,
                        best_dist as f32,
                    ))
                } else {
                    None
                }
            })
            .collect();

        Ok(cv_core::Matches {
            matches,
            mask: None,
        })
    }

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
    ) -> Result<Tensor<u8, cv_core::storage::CpuStorage<u8>>> {
        // A DoG level is single-channel by definition (SIFT runs on gray).
        for level in [dog_prev, dog_curr, dog_next] {
            crate::context::require_single_channel("sift_extrema", &level.shape)?;
        }
        let (h, w) = dog_curr.shape.hw();
        let prev = dog_prev
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Prev not on CPU".into()))?;
        let curr = dog_curr
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Curr not on CPU".into()))?;
        let next = dog_next
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Next not on CPU".into()))?;

        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // An empty level has no extrema: an empty mask of its shape. A
            // neighbour level smaller than the current one would be read out
            // of range.
            if dog_curr.shape.len() == 0 {
                return Tensor::from_vec(Vec::new(), dog_curr.shape)
                    .map_err(|e| crate::Error::RuntimeError(e.to_string()));
            }
            if dog_prev.shape.len() < dog_curr.shape.len()
                || dog_next.shape.len() < dog_curr.shape.len()
                || prev.len().min(curr.len()).min(next.len()) < h * w
            {
                return Err(crate::Error::InvalidInput(format!(
                    "sift_extrema: DoG levels {:?} / {:?} / {:?} differ in size",
                    dog_prev.shape, dog_curr.shape, dog_next.shape
                )));
            }
            let prev_f32: &[f32] = bytemuck::cast_slice(prev);
            let curr_f32: &[f32] = bytemuck::cast_slice(curr);
            let next_f32: &[f32] = bytemuck::cast_slice(next);
            let threshold_f32 = threshold.to_f32();
            let edge_threshold_f32 = edge_threshold.to_f32();

            let mut dst = vec![0u8; h * w];

            dst.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
                if y < 1 || y >= h - 1 {
                    return;
                }
                for x in 1..w - 1 {
                    let val = curr_f32[y * w + x];
                    if val.abs() <= threshold_f32 {
                        continue;
                    }

                    let mut is_max = true;
                    let mut is_min = true;

                    for ds in -1..=1 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                if ds == 0 && dx == 0 && dy == 0 {
                                    continue;
                                }
                                let neighbor_val = match ds {
                                    -1 => {
                                        prev_f32[(y as i32 + dy) as usize * w
                                            + (x as i32 + dx) as usize]
                                    }
                                    0 => {
                                        curr_f32[(y as i32 + dy) as usize * w
                                            + (x as i32 + dx) as usize]
                                    }
                                    1 => {
                                        next_f32[(y as i32 + dy) as usize * w
                                            + (x as i32 + dx) as usize]
                                    }
                                    _ => 0.0,
                                };
                                if neighbor_val >= val {
                                    is_max = false;
                                }
                                if neighbor_val <= val {
                                    is_min = false;
                                }
                            }
                        }
                    }

                    if is_max || is_min {
                        let dxx = curr_f32[y * w + x + 1] + curr_f32[y * w + x - 1] - 2.0 * val;
                        let dyy = curr_f32[(y + 1) * w + x] + curr_f32[(y - 1) * w + x] - 2.0 * val;
                        let dxy = (curr_f32[(y + 1) * w + x + 1]
                            - curr_f32[(y + 1) * w + x - 1]
                            - curr_f32[(y - 1) * w + x + 1]
                            + curr_f32[(y - 1) * w + x - 1])
                            / 4.0;

                        let tr = dxx + dyy;
                        let det = dxx * dyy - dxy * dxy;
                        let r = edge_threshold_f32;
                        if det > 0.0 && (tr * tr) / det < (r + 1.0) * (r + 1.0) / r {
                            row_out[x] = 1;
                        }
                    }
                }
            });

            Tensor::from_vec(dst, dog_curr.shape)
                .map_err(|e| crate::Error::RuntimeError(e.to_string()))
        } else {
            Err(crate::Error::NotSupported(
                "sift_extrema currently only supports f32 on CPU".into(),
            ))
        }
    }

    fn compute_sift_descriptors<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        image: &Tensor<T, S>,
        keypoints: &cv_core::KeyPoints,
    ) -> Result<cv_core::Descriptors> {
        // SIFT describes a gray (single-channel) scale-space image.
        crate::context::require_single_channel("compute_sift_descriptors", &image.shape)?;
        let (h, w) = image.shape.hw();
        let src = image
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Image not on CPU".into()))?;

        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // No keypoints: no descriptors. An empty image (or one with no
            // channels) has no pixel to describe a keypoint with: sampling
            // clamps to the border, and there is no border.
            if keypoints.keypoints.is_empty() {
                return Ok(cv_core::Descriptors {
                    descriptors: Vec::new(),
                });
            }
            if image.shape.len() == 0 || src.len() < h * w {
                return Err(crate::Error::InvalidInput(format!(
                    "compute_sift_descriptors: the image {:?} is empty",
                    image.shape
                )));
            }
            let src_f32: &[f32] = bytemuck::cast_slice(src);

            let descs: Vec<cv_core::Descriptor> = keypoints
                .keypoints
                .par_iter()
                .map(|kp| {
                    let cx = kp.x.to_f32();
                    let cy = kp.y.to_f32();
                    let size = kp.size.to_f32();
                    let angle_rad = kp.angle.to_f32() * std::f32::consts::PI / 180.0;

                    let cos_a = angle_rad.cos();
                    let sin_a = angle_rad.sin();

                    let mut hist = [0.0f32; 128];
                    let bin_width = size * 3.0;
                    let radius = (bin_width * 2.0) as i32;

                    for dy in -radius..=radius {
                        for dx in -radius..=radius {
                            let rx = (dx as f32 * cos_a + dy as f32 * sin_a) / bin_width;
                            let ry = (-dx as f32 * sin_a + dy as f32 * cos_a) / bin_width;

                            let r_bin_x = rx + 1.5;
                            let r_bin_y = ry + 1.5;

                            if r_bin_x > -1.0 && r_bin_x < 4.0 && r_bin_y > -1.0 && r_bin_y < 4.0 {
                                let x = (cx + dx as f32) as i32;
                                let y = (cy + dy as f32) as i32;

                                let g_x = utils::get_val_cpu(src_f32, w, h, x + 1, y)
                                    - utils::get_val_cpu(src_f32, w, h, x - 1, y);
                                let g_y = utils::get_val_cpu(src_f32, w, h, x, y + 1)
                                    - utils::get_val_cpu(src_f32, w, h, x, y - 1);
                                let mag = (g_x * g_x + g_y * g_y).sqrt();
                                let mut ori = g_y.atan2(g_x) - angle_rad;
                                while ori < 0.0 {
                                    ori += 2.0 * std::f32::consts::PI;
                                }
                                let o_bin = ori * 8.0 / (2.0 * std::f32::consts::PI);

                                let ix = r_bin_x.floor() as i32;
                                let iy = r_bin_y.floor() as i32;
                                let io = o_bin.floor() as i32;

                                if (0..4).contains(&ix) && (0..4).contains(&iy) {
                                    let bin_idx = (iy * 4 + ix) * 8 + (io % 8);
                                    hist[bin_idx as usize] += mag;
                                }
                            }
                        }
                    }

                    let mut norm_sq = 0.0;
                    for v in &hist {
                        norm_sq += v * v;
                    }
                    let norm_inv = 1.0 / (norm_sq.sqrt() + 1e-7);

                    // Lowe / OpenCV: clamp each normalised bin at 0.2, then
                    // *renormalise*, scale by 512 and round. Skipping the
                    // second normalisation left clamped descriptors shorter
                    // than unit length - and different from the GPU path,
                    // which does renormalise - shifting every distance.
                    let clamped: Vec<f32> = hist.iter().map(|&v| (v * norm_inv).min(0.2)).collect();
                    let norm2 = clamped.iter().map(|v| v * v).sum::<f32>().sqrt();
                    let scale = 512.0 / norm2.max(f32::EPSILON);
                    let data: Vec<u8> = clamped
                        .iter()
                        .map(|&v| (v * scale).round().clamp(0.0, 255.0) as u8)
                        .collect();

                    cv_core::Descriptor::new(data, *kp)
                })
                .collect();

            Ok(cv_core::Descriptors { descriptors: descs })
        } else {
            Err(crate::Error::NotSupported(
                "compute_sift_descriptors currently only supports f32 on CPU".into(),
            ))
        }
    }

    fn icp_correspondences<
        T: Float + bytemuck::Pod + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        src: &Tensor<T, S>,
        tgt: &Tensor<T, S>,
        max_dist: T,
    ) -> Result<Vec<(usize, usize, T)>> {
        let src_points = src
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Src not on CPU".into()))?;
        let tgt_points = tgt
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Tgt not on CPU".into()))?;

        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            let src_f32: &[f32] = bytemuck::cast_slice(src_points);
            let tgt_f32: &[f32] = bytemuck::cast_slice(tgt_points);
            let max_dist_f32 = max_dist.to_f32();

            // Each point is four floats `(x, y, z, 1)`, so the point count is
            // a quarter of the element count, as on the GPU. `shape.height`
            // read a `(1, N, 3)` cloud as N points of stride 4 and ran past
            // its end - even with no target point to compare against.
            let num_src = src.shape.len().min(src_f32.len()) / 4;
            let num_tgt = tgt.shape.len().min(tgt_f32.len()) / 4;
            if num_src == 0 || num_tgt == 0 {
                return Ok(Vec::new());
            }
            let max_dist_sq = max_dist_f32 * max_dist_f32;

            let correspondences: Vec<(usize, usize, T)> = (0..num_src)
                .into_par_iter()
                .filter_map(|si| {
                    let p_s = [src_f32[si * 4], src_f32[si * 4 + 1], src_f32[si * 4 + 2]];
                    let mut min_dist_sq = f32::MAX;
                    let mut best_ti = 0;
                    let mut found = false;

                    for ti in 0..num_tgt {
                        let dx = p_s[0] - tgt_f32[ti * 4];
                        let dy = p_s[1] - tgt_f32[ti * 4 + 1];
                        let dz = p_s[2] - tgt_f32[ti * 4 + 2];
                        let d2 = dx * dx + dy * dy + dz * dz;

                        if d2 < min_dist_sq {
                            min_dist_sq = d2;
                            best_ti = ti;
                            found = true;
                        }
                    }

                    if found && min_dist_sq <= max_dist_sq {
                        Some((si, best_ti, T::from_f32(min_dist_sq.sqrt())))
                    } else {
                        None
                    }
                })
                .collect::<Vec<(usize, usize, T)>>();

            Ok(correspondences)
        } else {
            Err(crate::Error::NotSupported(
                "icp_correspondences currently only supports f32 on CPU".into(),
            ))
        }
    }

    fn icp_accumulate<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        source: &Tensor<T, S>,
        target: &Tensor<T, S>,
        target_normals: &Tensor<T, S>,
        correspondences: &[(u32, u32)],
        transform: &nalgebra::Matrix4<T>,
    ) -> Result<(nalgebra::Matrix6<T>, nalgebra::Vector6<T>)> {
        let src_slice = source
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Src not on CPU".into()))?;
        let tgt_slice = target
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Tgt not on CPU".into()))?;
        let norm_slice = target_normals
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Normals not on CPU".into()))?;

        use std::any::TypeId;
        if TypeId::of::<T>() == TypeId::of::<f32>() {
            // Safety: we verified T == f32 via TypeId above.
            let src_f32: &[f32] = unsafe {
                std::slice::from_raw_parts(src_slice.as_ptr() as *const f32, src_slice.len())
            };
            let tgt_f32: &[f32] = unsafe {
                std::slice::from_raw_parts(tgt_slice.as_ptr() as *const f32, tgt_slice.len())
            };
            let norm_f32: &[f32] = unsafe {
                std::slice::from_raw_parts(norm_slice.as_ptr() as *const f32, norm_slice.len())
            };
            let transform = transform.map(|v| f64::from(v.to_f32()));

            // The system over some of the correspondences. The points are f32,
            // the arithmetic is f64: a running f32 total stops resolving its
            // addends, and `J^T J` far from the origin was not even positive
            // definite.
            let accumulate = |pairs: &[(u32, u32)]| {
                let mut ata = nalgebra::Matrix6::<f64>::zeros();
                let mut atb = nalgebra::Vector6::<f64>::zeros();
                for &(src_idx, tgt_idx) in pairs {
                    let src_idx = src_idx as usize;
                    let tgt_idx = tgt_idx as usize;

                    // The correspondence indices come from the correspondence
                    // search, which counts points from the tensor it was handed.
                    // If the two were built from different clouds - or the search
                    // ran against a different tensor than this accumulate - the
                    // indices run past the end and the indexing below panics with
                    // "index out of bounds". Skip rather than read past the buffer;
                    // a bad correspondence costs an inlier, not the whole call.
                    let src_ok = src_idx.saturating_mul(4).saturating_add(3) < src_f32.len();
                    // The target's normal is read at the target's index too: an
                    // empty (or short) normal set skips the pair as well.
                    let tgt_ok = tgt_idx.saturating_mul(4).saturating_add(3)
                        < tgt_f32.len().min(norm_f32.len());
                    if !src_ok || !tgt_ok {
                        continue;
                    }

                    let xyz = |data: &[f32], i: usize| {
                        nalgebra::Vector3::new(data[i * 4], data[i * 4 + 1], data[i * 4 + 2])
                            .cast::<f64>()
                    };
                    let p_trans = transform.transform_point(&xyz(src_f32, src_idx).into());
                    let n_tgt = xyz(norm_f32, tgt_idx);
                    let residual = (p_trans.coords - xyz(tgt_f32, tgt_idx)).dot(&n_tgt);

                    let cross = p_trans.coords.cross(&n_tgt);
                    let jacobian = nalgebra::Vector6::new(
                        n_tgt.x, n_tgt.y, n_tgt.z, cross.x, cross.y, cross.z,
                    );

                    ata += jacobian * jacobian.transpose();
                    atb += jacobian * residual;
                }
                (ata, atb)
            };
            // Fixed chunks, added up in order, so the result does not depend on
            // the thread count.
            let partials: Vec<_> = correspondences
                .par_chunks(4096)
                .map(accumulate)
                .collect();
            let (ata, atb) = partials.into_iter().fold(
                (nalgebra::Matrix6::zeros(), nalgebra::Vector6::zeros()),
                |sum, part| (sum.0 + part.0, sum.1 + part.1),
            );

            let ata_t = ata.map(|v| T::from_f32(v as f32));
            let atb_t = atb.map(|v| T::from_f32(v as f32));
            Ok((ata_t, atb_t))
        } else {
            Err(crate::Error::NotSupported(
                "icp_accumulate currently only supports f32 on CPU".into(),
            ))
        }
    }

    fn akaze_diffusion<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        input: &Tensor<T, S>,
        k: T,
        tau: T,
        diffusivity: crate::context::DiffusivityType,
    ) -> crate::Result<Tensor<T, S>> {
        // AKAZE's nonlinear scale space is built on a gray image.
        crate::context::require_single_channel("akaze_diffusion", &input.shape)?;
        use crate::context::DiffusivityType;

        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        // An empty image diffuses to an empty image.
        if input.shape.len() == 0 {
            return zeros_tensor(input.shape, input.dtype);
        }
        let mut output_storage =
            S::new(input.shape.len(), T::ZERO).map_err(crate::Error::MemoryError)?;
        let dst = output_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        let k2 = k * k;

        // Conductance function based on diffusivity type
        let conductance = |grad_sq: T| -> T {
            match diffusivity {
                DiffusivityType::PeronaMalik1 => (-grad_sq / k2).exp(),
                DiffusivityType::PeronaMalik2 => T::ONE / (T::ONE + grad_sq / k2),
                DiffusivityType::Weickert => {
                    if grad_sq > T::ZERO {
                        let ratio = grad_sq / k2;
                        T::ONE - (-T::from_f64(3.315) / (ratio * ratio)).exp()
                    } else {
                        T::ONE
                    }
                }
                DiffusivityType::Charbonnier => T::ONE / (T::ONE + grad_sq / k2).sqrt(),
            }
        };

        dst.par_chunks_mut(w).enumerate().for_each(|(y, row_out)| {
            for x in 0..w {
                let center = src[y * w + x];

                let n = src[if y > 0 { (y - 1) * w + x } else { y * w + x }];
                let s = src[if y < h - 1 {
                    (y + 1) * w + x
                } else {
                    y * w + x
                }];
                let west = src[if x > 0 { y * w + (x - 1) } else { y * w + x }];
                let east = src[if x < w - 1 {
                    y * w + (x + 1)
                } else {
                    y * w + x
                }];

                let grad_n = n - center;
                let grad_s = s - center;
                let grad_w = west - center;
                let grad_e = east - center;

                let g_n = conductance(grad_n * grad_n);
                let g_s = conductance(grad_s * grad_s);
                let g_w = conductance(grad_w * grad_w);
                let g_e = conductance(grad_e * grad_e);

                row_out[x] =
                    center + tau * (g_n * grad_n + g_s * grad_s + g_w * grad_w + g_e * grad_e);
            }
        });

        Ok(Tensor {
            storage: output_storage,
            shape: input.shape,
            dtype: input.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn akaze_derivatives<
        T: Float + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
    ) -> crate::Result<(Tensor<T, S>, Tensor<T, S>, Tensor<T, S>)> {
        // AKAZE's nonlinear scale space is built on a gray image.
        crate::context::require_single_channel("akaze_derivatives", &input.shape)?;
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();
        // An empty image has empty derivatives.
        if input.shape.len() == 0 {
            return Ok((
                zeros_tensor(input.shape, input.dtype)?,
                zeros_tensor(input.shape, input.dtype)?,
                zeros_tensor(input.shape, input.dtype)?,
            ));
        }

        let mut lx_storage =
            S::new(input.shape.len(), T::ZERO).map_err(crate::Error::MemoryError)?;
        let mut ly_storage =
            S::new(input.shape.len(), T::ZERO).map_err(crate::Error::MemoryError)?;
        let mut ldet_storage =
            S::new(input.shape.len(), T::ZERO).map_err(crate::Error::MemoryError)?;

        let lx_slice = lx_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;
        let ly_slice = ly_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;
        let ldet_slice = ldet_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        let get_val = |x: i32, y: i32| -> T {
            let cx = x.clamp(0, w as i32 - 1) as usize;
            let cy = y.clamp(0, h as i32 - 1) as usize;
            src[cy * w + cx]
        };

        lx_slice
            .par_chunks_mut(w)
            .zip(ly_slice.par_chunks_mut(w))
            .zip(ldet_slice.par_chunks_mut(w))
            .enumerate()
            .for_each(|(y, ((row_lx, row_ly), row_ldet))| {
                let y = y as i32;
                for x in 0..w {
                    let x = x as i32;
                    // Scharr: [3, 10, 3] smoothing, central difference,
                    // / 32 for unit gain on a unit ramp. The taps were
                    // [1, 3, 1], a gain of 10/32 = 0.3125.
                    let lx = (T::from_f32(3.0) * get_val(x + 1, y - 1)
                        + T::from_f32(10.0) * get_val(x + 1, y)
                        + T::from_f32(3.0) * get_val(x + 1, y + 1))
                        - (T::from_f32(3.0) * get_val(x - 1, y - 1)
                            + T::from_f32(10.0) * get_val(x - 1, y)
                            + T::from_f32(3.0) * get_val(x - 1, y + 1));

                    let ly = (T::from_f32(3.0) * get_val(x - 1, y + 1)
                        + T::from_f32(10.0) * get_val(x, y + 1)
                        + T::from_f32(3.0) * get_val(x + 1, y + 1))
                        - (T::from_f32(3.0) * get_val(x - 1, y - 1)
                            + T::from_f32(10.0) * get_val(x, y - 1)
                            + T::from_f32(3.0) * get_val(x + 1, y - 1));

                    row_lx[x as usize] = lx / T::from_f32(32.0);
                    row_ly[x as usize] = ly / T::from_f32(32.0);

                    let lxx =
                        get_val(x + 1, y) + get_val(x - 1, y) - T::from_f32(2.0) * get_val(x, y);
                    let lyy =
                        get_val(x, y + 1) + get_val(x, y - 1) - T::from_f32(2.0) * get_val(x, y);
                    let lxy = (get_val(x + 1, y + 1) + get_val(x - 1, y - 1)
                        - get_val(x - 1, y + 1)
                        - get_val(x + 1, y - 1))
                        / T::from_f32(4.0);

                    row_ldet[x as usize] = lxx * lyy - lxy * lxy;
                }
            });

        Ok((
            Tensor {
                storage: lx_storage,
                shape: input.shape,
                dtype: input.dtype,
                _phantom: std::marker::PhantomData,
            },
            Tensor {
                storage: ly_storage,
                shape: input.shape,
                dtype: input.dtype,
                _phantom: std::marker::PhantomData,
            },
            Tensor {
                storage: ldet_storage,
                shape: input.shape,
                dtype: input.dtype,
                _phantom: std::marker::PhantomData,
            },
        ))
    }

    fn akaze_contrast_k<
        T: Float + 'static,
        S: Storage<T> + cv_core::StorageFactory<T> + 'static,
    >(
        &self,
        input: &Tensor<T, S>,
    ) -> crate::Result<T> {
        // AKAZE's contrast factor is taken from a gray image.
        crate::context::require_single_channel("akaze_contrast_k", &input.shape)?;
        let src = input
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Input not on CPU".into()))?;
        let (h, w) = input.shape.hw();

        // Sample gradients. Zero gradients are excluded, as OpenCV's
        // `compute_k_percentile` does: on a mostly flat image (a small bright
        // square on black, blurred) they put the 70th percentile at k = 0, and
        // the Perona-Malik conductance `1 / (1 + |grad|^2 / k^2)` then turned
        // 4032 of 4096 pixels into NaN (`0 / 0`) in a single diffusion step.
        // Too small for a central difference, or no pixels at all (a plane
        // with no channels): OpenCV's fallback contrast.
        if h < 3 || w < 3 || src.len() < h * w {
            return Ok(T::from_f32(0.03));
        }
        let mut mags: Vec<T> = (1..h - 1)
            .into_par_iter()
            .flat_map(|y| {
                let mut row_mags = Vec::with_capacity(w);
                for x in 1..w - 1 {
                    let lx = src[y * w + x + 1] - src[y * w + x - 1];
                    let ly = src[(y + 1) * w + x] - src[(y - 1) * w + x];
                    let mag = (lx * lx + ly * ly).sqrt();
                    if mag > T::ZERO {
                        row_mags.push(mag);
                    }
                }
                row_mags
            })
            .collect();

        if mags.is_empty() {
            return Ok(T::from_f32(0.03));
        }

        mags.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let idx = (mags.len() as f32 * 0.7) as usize;
        Ok(mags[idx.min(mags.len() - 1)])
    }

    fn spmv<T: Float + 'static, S: Storage<T> + cv_core::StorageFactory<T> + 'static>(
        &self,
        row_ptr: &[u32],
        col_indices: &[u32],
        values: &[T],
        x: &Tensor<T, S>,
    ) -> crate::Result<Tensor<T, S>> {
        let x_slice = x
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("X not on CPU".into()))?;

        // Validate the CSR inputs up front so malformed data returns an error
        // instead of panicking on the `row_ptr.len() - 1` underflow below.
        if row_ptr.is_empty() {
            return Err(crate::Error::InvalidInput(
                "spmv: row_ptr must contain at least one element".into(),
            ));
        }
        if col_indices.len() != values.len() {
            return Err(crate::Error::InvalidInput(format!(
                "spmv: col_indices ({}) and values ({}) must have equal length",
                col_indices.len(),
                values.len()
            )));
        }
        if row_ptr[0] != 0 || *row_ptr.last().unwrap() as usize != col_indices.len() {
            return Err(crate::Error::InvalidInput(
                "spmv: malformed CSR row_ptr (must start at 0 and end at nnz)".into(),
            ));
        }
        if row_ptr.windows(2).any(|p| p[0] > p[1]) {
            return Err(crate::Error::InvalidInput(
                "spmv: row_ptr must be non-decreasing".into(),
            ));
        }
        let n_cols = x_slice.len();
        if col_indices.iter().any(|&c| c as usize >= n_cols) {
            return Err(crate::Error::InvalidInput(format!(
                "spmv: column index out of range (columns = {})",
                n_cols
            )));
        }

        let rows = row_ptr.len() - 1;
        let mut y_storage = S::new(rows, T::ZERO).map_err(crate::Error::MemoryError)?;
        let y_slice = y_storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Output not on CPU".into()))?;

        y_slice.par_iter_mut().enumerate().for_each(|(i, val)| {
            let start = row_ptr[i] as usize;
            let end = row_ptr[i + 1] as usize;
            let mut sum = T::ZERO;
            for j in start..end {
                sum += values[j] * x_slice[col_indices[j] as usize];
            }
            *val = sum;
        });

        Ok(Tensor {
            storage: y_storage,
            shape: cv_core::TensorShape::new(1, rows, 1),
            dtype: x.dtype,
            _phantom: std::marker::PhantomData,
        })
    }

    fn mog2_update<T: Float + 'static, S1: Storage<T> + 'static, S2: Storage<u32> + 'static>(
        &self,
        frame: &Tensor<T, S1>,
        model: &mut Tensor<T, S1>,
        mask: &mut Tensor<u32, S2>,
        params: &crate::context::Mog2Params<T>,
    ) -> crate::Result<()> {
        let frame_data = frame
            .storage
            .as_slice()
            .ok_or_else(|| crate::Error::MemoryError("Frame not on CPU".into()))?;
        let model_data: &mut [T] = model
            .storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Model not on CPU".into()))?;
        let mask_data: &mut [u32] = mask
            .storage
            .as_mut_slice()
            .ok_or_else(|| crate::Error::MemoryError("Mask not on CPU".into()))?;

        // Parameters against the frame and buffers, as on the GPU. No
        // pixels: nothing to update or classify.
        let model_len = model.shape.len().min(model_data.len());
        let mask_len = mask.shape.len().min(mask_data.len());
        if !crate::context::validate_mog2(&frame.shape, model_len, mask_len, params)? {
            return Ok(());
        }

        let width = params.width as usize;
        let _height = params.height as usize;
        let n_mixtures = params.n_mixtures as usize;
        let alpha = params.alpha;
        let var_threshold = params.var_threshold;
        let background_ratio = params.background_ratio;
        let var_init = params.var_init;
        let var_min = params.var_min;
        let var_max = params.var_max;
        let adaptive = params.adaptive_k != 0;
        let max_k = params.max_components as usize;

        // Per-pixel stride in the model buffer:
        // Fixed mode: n_mixtures * 3
        // Adaptive mode: max_components * 3 + 1 (extra slot for K counter)
        let pix_stride = if adaptive {
            max_k * 3 + 1
        } else {
            n_mixtures * 3
        };

        mask_data
            .par_chunks_mut(width)
            .zip(model_data.par_chunks_mut(width * pix_stride))
            .enumerate()
            .for_each(|(y, (mask_row, model_row))| {
                for x in 0..width {
                    let pixel = frame_data[y * width + x];
                    let pix_model = &mut model_row[x * pix_stride..(x + 1) * pix_stride];

                    // Determine effective K for this pixel
                    let effective_k = if adaptive {
                        // K is stored at the last slot of the pixel block
                        let k_raw = pix_model[max_k * 3].to_f32() as usize;
                        k_raw.max(1).min(max_k)
                    } else {
                        n_mixtures
                    };

                    let mut fit_idx = None;
                    let mut foreground = true;
                    let mut total_weight = T::ZERO;

                    for m in 0..effective_k {
                        let m_base = m * 3;
                        let weight = pix_model[m_base];
                        let mean = pix_model[m_base + 1];
                        let var = pix_model[m_base + 2];

                        if weight < T::from_f32(1e-5) {
                            continue;
                        }

                        let diff = pixel - mean;
                        if diff * diff < var_threshold * var {
                            fit_idx = Some(m);
                            if total_weight < background_ratio {
                                foreground = false;
                            }
                            break;
                        }
                        total_weight += weight;
                    }

                    mask_row[x] = if foreground { 255u32 } else { 0u32 };

                    let mut current_k = effective_k;

                    if let Some(idx) = fit_idx {
                        for m in 0..current_k {
                            let m_base = m * 3;
                            if m == idx {
                                let w_val = pix_model[m_base];
                                let alpha_m = alpha / w_val.max(T::from_f32(1e-5));
                                pix_model[m_base] += alpha * (T::ONE - w_val);
                                let diff = pixel - pix_model[m_base + 1];
                                pix_model[m_base + 1] += alpha_m * diff;
                                let new_var = pix_model[m_base + 2]
                                    + alpha_m * (diff * diff - pix_model[m_base + 2]);
                                pix_model[m_base + 2] = new_var.clamp(var_min, var_max);
                            } else {
                                pix_model[m_base] *= T::ONE - alpha;
                            }
                        }

                        // Adaptive: prune components with weight below threshold
                        if adaptive {
                            let weight_threshold = T::from_f32(0.01);
                            let mut write = 0;
                            for read in 0..current_k {
                                let rb = read * 3;
                                if pix_model[rb] >= weight_threshold || read == idx {
                                    if write != read {
                                        let wb = write * 3;
                                        pix_model[wb] = pix_model[rb];
                                        pix_model[wb + 1] = pix_model[rb + 1];
                                        pix_model[wb + 2] = pix_model[rb + 2];
                                    }
                                    write += 1;
                                }
                            }
                            // Zero out removed slots
                            for m in write..current_k {
                                let mb = m * 3;
                                pix_model[mb] = T::ZERO;
                                pix_model[mb + 1] = T::ZERO;
                                pix_model[mb + 2] = T::ZERO;
                            }
                            current_k = write.max(1);
                        }
                    } else if adaptive {
                        // No match in adaptive mode: grow K if possible, else replace weakest
                        if current_k < max_k {
                            // Add new component at position current_k
                            let m_base = current_k * 3;
                            pix_model[m_base] = alpha;
                            pix_model[m_base + 1] = pixel;
                            pix_model[m_base + 2] = var_init;
                            current_k += 1;
                            // Decay existing weights
                            for m in 0..current_k - 1 {
                                pix_model[m * 3] *= T::ONE - alpha;
                            }
                        } else {
                            // Replace weakest component
                            let mut min_w_idx = 0;
                            let mut min_w = T::from_f32(2.0);
                            for m in 0..current_k {
                                if pix_model[m * 3] < min_w {
                                    min_w = pix_model[m * 3];
                                    min_w_idx = m;
                                }
                            }
                            let m_base = min_w_idx * 3;
                            pix_model[m_base] = alpha;
                            pix_model[m_base + 1] = pixel;
                            pix_model[m_base + 2] = var_init;
                            // Decay existing weights
                            for m in 0..current_k {
                                if m != min_w_idx {
                                    pix_model[m * 3] *= T::ONE - alpha;
                                }
                            }
                        }
                    } else {
                        // Fixed mode: replace weakest component
                        let mut min_w_idx = 0;
                        let mut min_w = T::from_f32(2.0);
                        for m in 0..n_mixtures {
                            if pix_model[m * 3] < min_w {
                                min_w = pix_model[m * 3];
                                min_w_idx = m;
                            }
                        }
                        let m_base = min_w_idx * 3;
                        pix_model[m_base] = alpha;
                        pix_model[m_base + 1] = pixel;
                        pix_model[m_base + 2] = var_init;
                    }

                    // Write back K for adaptive mode
                    if adaptive {
                        pix_model[max_k * 3] = T::from_f32(current_k as f32);
                    }

                    // Renormalize weights so they sum to 1.0
                    let active_k = if adaptive { current_k } else { n_mixtures };
                    let mut total_w = T::ZERO;
                    for m in 0..active_k {
                        total_w += pix_model[m * 3];
                    }
                    if total_w > T::from_f32(1e-5) {
                        for m in 0..active_k {
                            pix_model[m * 3] /= total_w;
                        }
                    }

                    // Sort components by weight/variance ratio (descending)
                    // Use simple insertion sort since K is small
                    for i in 1..active_k {
                        let i_base = i * 3;
                        let i_w = pix_model[i_base];
                        let i_mean = pix_model[i_base + 1];
                        let i_var = pix_model[i_base + 2];
                        let i_ratio = i_w / i_var.max(T::from_f32(1e-10));

                        let mut j = i;
                        while j > 0 {
                            let j_base = (j - 1) * 3;
                            let j_ratio =
                                pix_model[j_base] / pix_model[j_base + 2].max(T::from_f32(1e-10));
                            if j_ratio >= i_ratio {
                                break;
                            }
                            // Shift component j-1 to position j
                            let jd = j * 3;
                            pix_model[jd] = pix_model[j_base];
                            pix_model[jd + 1] = pix_model[j_base + 1];
                            pix_model[jd + 2] = pix_model[j_base + 2];
                            j -= 1;
                        }
                        let j_base = j * 3;
                        pix_model[j_base] = i_w;
                        pix_model[j_base + 1] = i_mean;
                        pix_model[j_base + 2] = i_var;
                    }
                }
            });
        Ok(())
    }
}
