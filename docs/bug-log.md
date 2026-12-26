# Bug and defect log

Every defect found and fixed in this repository, with the evidence that found it
and the measurement that confirmed the fix. Grouped by where the defect lived.
Nothing here is theoretical: each entry was reproduced on real data or a real
test, and the "found by" column says which.

## Rendering and image processing

| Defect | Found by | Fix |
| --- | ---: | --- |
| Marching-cubes edge table row 33 dropped edge 9, emitting a bogus vertex with a zero normal for cube index `0x21` | reading the table against `tri_table` | Corrected `0x139` → `0x339`; also row 222 |
| Canny non-maximum suppression compared the wrong diagonals, thinning along edges instead of across them, so edges differed from OpenCV | CPU/GPU parity review | Swapped the direction arms on both the CPU path and `canny.wgsl` |
| Canny hysteresis wrote 0/1 on the CPU and 0/255 on the GPU — a 255× difference for the same edge | parity test | CPU now writes 255 |
| `resize` ignored its `Interpolation` argument and always returned bilinear, so `Nearest`/`Cubic`/`Lanczos` were silently wrong | code review of a reported wrong result | Dispatches per variant; `Cubic` and `Lanczos-3` implemented rather than faked |
| `warp_perspective` treated the caller's matrix as dst→src while `warp_affine` inverted it first, so an OpenCV-style forward homography came out inverted | convention mismatch found while unifying | Both now take a forward (src→dst) homography |
| `sharpen` added `1 + amount` at the kernel centre, giving DC gain `1 + amount` and brightening every image | DC-gain analysis | Centre term is now `1 + 4·amount`, unit gain |
| `rfft` on empty input sliced `spectrum[..1]` on an empty `Vec` | audit | Returns empty |
| Sobel/Harris/GFTT: `sobel_kernels_1d`, `gaussian_kernel_1d`, `pixel_at`, `compute_sobel_gradients` existed verbatim in three places | dedup audit | Hoisted to `cv-features::gradients` |
| Cubic and Lanczos kernels duplicated verbatim inside `cv-imgproc` | dedup audit | One private `kernels` module |

## GPU / HAL

| Defect | Found by | Fix |
| --- | ---: | --- |
| A compute dispatch ran in one piece however long it took, so on an integrated GPU a brute-force k-NN blocked the compositor for seconds and the amdgpu driver reset the GPU, ending the desktop session | kernel log (`ring gfx timeout`, victim `gnome-shell`) while timing kernels on a Radeon 890M | `GpuContext::run_kernel` splits every dispatch by measured time (4 ms per submission on GPUs with shared memory, 10 ms on others) and is the only launch path, which `tests/gpu_pacing.rs` checks. `cubecl_launch::run` does the same for the CubeCL kernels |
| One workgroup of a brute-force kernel visited every target: 90 to 170 ms at 1M points on an RTX 5070 Ti, which no split between workgroups can shorten | timing single workgroups | k-NN, ICP search, descriptor matching, ray casting, vertex normals and brute-force normals visit 16384 targets per pass and keep their state in the output |
| `mesh_gpu::compute_bounds` reduced all vertices in a single invocation | search for kernels that cannot be split | uses the parallel point cloud bounds kernel |
| The GPU buffer pool kept up to eight buffers of every size, without a total | review of what the library holds on a shared-memory GPU | at most 512 MiB idle per device |
| `DeviceSelector::Default` took the first adapter listed, which may be the integrated GPU beside a discrete one | the same review | prefers a discrete GPU |
| `*%` is not a WGSL operator — 9 sites, so the spatial-hash shaders failed to parse and the GPU spatial ICP path had never run | running `perf_tests` on a real GPU | Replaced with `*`, which already wraps |
| The spatial-hash correspondence shader read bucket entries through a binding pointing at the counts buffer, so every lookup returned 0 and all correspondences silently mapped to target 0 | reading the bind group against the shader | Correct buffer; counts and buckets merged into one table to stay inside the 4-storage-buffer limit |
| `voxel_grid_downsample` sized its output for `vec3<f32>` at 12 bytes/element while WGSL strides 16, so writes past ~¾ capacity went out of bounds | layout arithmetic | Buffer sized for the stride; element count matches the tensor shape |
| `tsdf_gpu::extract_surface` dispatched 1-D while indexing 3-D, so only the `y=0,z=0` row was ever written | dispatch arithmetic | `(vol_x.div_ceil(64), vol_y, vol_z)` |
| `pointcloud.rs` normals dispatched `num_points` workgroups for a `@workgroup_size(256)` shader — 256× the work | dispatch arithmetic | `div_ceil(256)` |
| Device creation requested 256 MiB limits unconditionally, failing on adapters advertising less | limits review | `min()` against `adapter.limits()` |
| GPU `nms_boxes` suppressed in input order without sorting by score, so it disagreed with the CPU path and returned a different, incorrect set | parity test | Sorts by score first |
| TV-L1 warp bound the packed flow buffer to both `input_flow_x` and `input_flow_y`, so u and v were the same component; the same aliasing affected the divergence pass | reading the bindings | Indexed by plane offset |
| GPU `farneback` labelled its flow `(2, h, w)` but stored (u, v) interleaved per pixel. Beyond the layout it diverged (mean endpoint error ~2e7 px on a 1.5 px shift): the update had the data term's sign flipped, used the full xy coefficient where the paper's A has half of it, added a correction that already contained the current flow to that flow, updated the flow in place while neighbouring threads read it, weighted the window by `poly_sigma` instead of `window_size`, fitted the polynomial on a `poly_n`-wide window (OpenCV's is `2 poly_n + 1`) and upsampled with align-corners scaling | synthetic pairs with known flow, and OpenCV 4.13 / 5.0 on the same frames | Ported OpenCV's FarnebackUpdateMatrices / UpdateFlow (box and Gaussian), pyramid and polynomial expansion; planar flow throughout. EPE 0.008 px (shift), 0.13 (rotation + zoom); within 0.0005 px of OpenCV in the interior. `tests/gpu_dense_optical_flow.rs` |
| GPU `tvl1_optical_flow` was not TV-L1: the divergence it computed was never read (no TV term), the dual step indexed six planes of a two-plane buffer, every warp re-warped the previous warp, there was no pyramid, and `lambda * theta` was `theta / tau`. Its error (6-12 px) was worse than reporting zero flow | same | Ported OpenCV DualTVL1 (bicubic warp, thresholding, primal-dual steps, median filter, pyramid); EPE 0.043 px on a 1.5 px shift (OpenCV 5.0: 0.043), within 0.002 px of OpenCV in the interior |
| `template_matching`, `sparse` and `subtract` underflowed or panicked on mismatched/empty input | audit | Return errors |
| Non-`f32` inputs hit `downcast_ref::<GpuStorage<f32>>().unwrap()` and panicked | audit | `DataType` guards |
| `Mog2Params` implemented `bytemuck::Pod` for every `T: Float`, but the layout has padding at `T = f64`, so safe code could read uninitialised bytes | unsafe review | Concrete `f32`-only impl plus a size assertion |
| `ThresholdParams` had the same over-broad bound (`u8` would be unsound) and ran `bytes_of` before its dtype check | unsafe review | Bound tightened, guard moved first |
| Device limits were chosen by wgpu, so a multi-GPU machine's device was not controllable or attributable | reproducibility audit | `DeviceSelector` (Default/Discrete/Integrated/name/index); a non-matching name errors rather than falling back |
| `pointer_safety_tests.rs` transmuted `f32`→`f32` and never touched the code it was named after, so it could not catch a removed guard | code review | Rewritten to drive the real entry points and assert `NotSupported` for non-`f32` |
| ORB's `detect_ctx` fed a `[0,1]`-normalised tensor to FAST with a 0..255 threshold, so no corner could ever score | audit | Thresholds now in the same units as the data |
| `orb_detect_and_compute` returned the full detection list beside a shorter descriptor list — a 31x31 patch reaching past the frame is dropped by `extract`, so on a 160x120 test frame 216 keypoints came back against 154 descriptors, and every index past the first drop referred to a different keypoint | audit, after the `wta_k` investigation turned up three dead ORB fields | Returns the descriptors' own keypoints, so the two are index-parallel by contract; two tests pin it, one of which fails on the old code with exactly this 216-vs-154 mismatch |
| Point-to-plane ICP reported the caller's initial transform with `fitness: 1.0` and `inlier_rmse: 0.0` whenever the target cloud had no normals: the accumulation body was skipped for every correspondence, `ata` stayed a zero matrix, the update was silently skipped — and a target without normals is the ordinary case, since `PointCloud` makes the field optional | review of the registration crate | counts the correspondences that contributed geometry and returns `None` below three; RMSE divided by that count rather than the number offered |
| Colored ICP's photometric Jacobian ignored all three arguments and returned a constant, so its `J Jᵀ` block was rank 1 and the normal equations singular for any `lambda < 1` — the solver never moved while the function reported success | same review | derived from the point's coordinates scaled by the luma difference, so the block is full rank |
| A singular `ata` in colored ICP was handled by `if let Some(..) = ata.try_inverse()`, so the update was silently skipped and the initial transform was returned with `fitness: 1.0` | same | returns `None`; the step is solved by QR least squares, since a Gauss-Newton step is `A⁻¹b` only when well-conditioned and `try_inverse` rejects merely ill-conditioned matrices |
| Colored ICP normalised a possibly-zero difference vector to get a fallback normal, giving NaN that propagated through the whole Jacobian; a zero difference is what an already-aligned pair produces | same | `try_normalize` with a zero fallback |
| `f_score` returned `NaN` for `precision = inf` (`inf / inf`), which passed its `denominator <= 0.0` guard and contradicted the module's claim that it is total | same review | non-finite inputs yield 0.0 |
| `Orb` declared `wta_k`, `edge_threshold` and `first_level` as fields with no setter and no reader, so the struct read as supported configuration that did nothing | same audit | `first_level` removed; a comment states plainly which spec behaviour is not implemented, with the measurement behind it |
| ORB's pyramid scale was computed, stored in `kp.size`, and then never read — the descriptor sampled a fixed 31x31 pattern regardless of the level, so a corner found at level 0 and at level 5 produced bit-identical descriptions and the pyramid bought nothing | audit of `kp.size` after the dead-field sweep | `Orb::with_scale_aware_descriptor` scales the sampling to each keypoint's own level. Opt-in, since on corrected measurement it helps only ETH3D electro (3/5 -> 4/5) and costs courtyard a view |
| GPU `warp` dispatched `dst_w.div_ceil(4).div_ceil(16)` while the shader indexes one pixel per invocation with 16-wide workgroups — a quarter of the destination width was never written, and for a 64-wide destination only the first 16 columns were | review of the HAL GPU dispatch arithmetic | `div_ceil(16)` |
| GPU `warp` clamped output to [0, 255]; the CPU backend does not, so an f32 warp of any tensor outside that range returned different data per backend | same review | clamp removed |
| GPU `optical_flow_lk` read its initial guess from a buffer created with `create_buffer` and never seeded, sampling gradients at uninitialised coordinates and in practice returning the input points unchanged | same review | buffer seeded from the initial points, matching the CPU and the shader's own comment |
| GPU `tsdf_raycast` returned 0.0 outside the volume where the CPU returns 1.0 — 0.0 is the iso-surface, so a ray leaving the volume reported a surface hit on the boundary, putting a shell of phantom depth around any partially-observed volume | same review | returns 1.0, matching the CPU |
| `fast_detect` guarded rows with `y >= h - 3` on a `usize`, which wraps below 3 so the guard never fired and the loop read past the end of the source; any frame under 7px triggered it | same review | returns an all-zero response map, covered by a new test |
| `compute_hybrid`, `voxel_to_point_normal_transfer` and `normals_cpu_analytic` returned fabricated results — identity pose with `fitness: 0.0`, zero vectors per point, and zero normals from the *only* CPU fallback — where a caller had no way to tell absence from data | same review | all three report absence now |
| The Lowe ratio test kept the most ambiguous matches: `0.0/0.0` is NaN and `NaN > threshold` is false, so a zero second-best distance — exactly the duplicate-descriptor case the test exists to reject — was kept and flowed into track building and PnP | review of the feature pipeline | a zero second-best distance is rejected explicitly |
| A `CV_SFM_DIAG_SPAN` environment variable left over from my own diagnostics changed seed ranking, contradicting the module's documented determinism guarantee | the same review | removed; the tree was audited for the pattern and the remaining env vars are legitimate configuration |
| GPU stereo matching never ran: `stereo_match.wgsl` declared `fn get_pixel(data: ptr<storage, ...>)` and WGSL forbids passing a storage-space pointer into a function, so every dispatch was a hard validation failure | parity harness covering operations `multi_gpu_tests.rs` omits | reads the bound arrays through a module-scope index helper |
| The separable Gaussian blur had no channel concept, indexing `y * width + x` — a 3-channel image was blurred as one long row, every output pixel averaging all three planes: 26% mean relative error against the CPU, over 100% on some pixels | same | carries `channels` in the uniform, dispatches `width * channels`, indexes `(y * width + x) * channels + ch` |
| …and then still wrote only the first plane: the invocation index was mapped as `x = gid % total, ch = gid / total`, which is backwards for a channels-innermost `(c, h, w)` layout, so `ch` was 0 for every invocation | printing the first row of each plane — channel 0 exact, channels 1 and 2 all zero | `x = gid / c, ch = gid % c`; all three channels now match the CPU, worst difference 0.375 against 1,695,618 |
| GPU ICP never ran, for four independent reasons: the shader used `new` as a local (a WGSL reserved word) and passed a storage-space pointer into a function (forbidden); six storage bindings against a device limit of four, so the pipeline could not be created; points read at a stride of 3 instead of the 4 the caller's `(1, N, 4)` packing uses; and `icp_correspondences` used `shape.height` as the point count, correct only for a `(3, N, 1)` layout | parity harness plus a new `every_shader_compiles` test | helpers inlined, accumulators merged into one buffer, point arrays interleaved, stride and count corrected. Verified on hardware: CPU and GPU both recover a known 2cm offset as -0.02000 |
| The ctx ICP loop uploaded the source once and never re-transformed it, so the correspondence set was a fixed point and the "ICP" was one Gauss-Newton step repeated | same | the running pose is applied before each search; the existing parity test takes the CPU early-return and never reached it |
| GPU SpMV never ran: `spmv.wgsl` declared a `SparseMatrix` struct with runtime-sized array fields, which WGSL rejects ("Field 'row_ptr' can't be dynamically-sized"), and the struct was never used; the shader then needed five storage bindings against a limit of four | divergence probe over operations the parity suite omits | dead struct removed; `row_ptr` and `col_indices` concatenated into one buffer, which is natural for CSR, with lengths in a uniform |
| CPU `icp_accumulate` indexed the point arrays with correspondence indices and no bounds check, panicking with "index out of bounds: the len is 12 but the index is 12" when the correspondences came from a different cloud | same | a bad correspondence costs an inlier rather than the whole call |
| Fast global registration had no ratio test, so a target set whose FPFH histograms were all alike gave every source point the same nearest target and the correspondence set collapsed to `(i, 0)` — physically impossible, and returned as `Ok` with `fitness = 0.625, rmse = 0` | same | Lowe ratio test drops ambiguous matches; the sibling RANSAC entry point already validated, this one did not |
| `FastGlobalRegistrationOption::maximum_iterations` was read by nothing, so tightening it had no effect; `tuple_scale` was equally dead | same | the first is removed, the second is now the ratio test, and every remaining field is documented and read |
| The LBVH build declared five storage bindings against a device limit of four, so no pipeline in the file could be created. Because wgpu derives the layout per entry point, `compute_aabbs` pushed the two tree entry points over the limit even though neither touches three of the four buffers it needs | divergence probe | split into `lbvh_build.wgsl` (tree, two buffers) and `lbvh_aabb.wgsl` (AABB, four); each pipeline also needs its own bind group, since wgpu keys those to the exact pipeline |
| `read_las`, the PLY reader and two PCD paths each reserved output memory using a count read from the file's own header, so a few bytes could request tens of gigabytes — `element vertex 40000000000` is about 300 GB, and one PCD header cost three separate allocations | IO audit | clamped to 200M, well above any real cloud and low enough to keep the reservation under ~2.4 GB; the vectors still grow for genuinely large files |
| The CPU `warp` guarded its bilinear sample with `sx < w - 1`, excluding the last valid column, so the final column of every destination row was never written and kept the zero it was initialised with — while the GPU sampled it correctly. 89 of 1961 pixels on a 53-wide identity warp, and the CPU was the wrong one | table-driven CPU/GPU parity sweep | bound is inclusive, and `x1`/`y1` are clamped since `x0 + 1` would otherwise index past the row |
| `hough.wgsl` and `hough_circles.wgsl` read their input with the packed-u8 idiom while the host binds a float tensor, so almost every pixel looked black and was skipped before voting | parity sweep | both shaders read `array<f32>` directly; this is the third instance of that class (after Canny and `match_template`) |
| The half-extent in that fix was computed as `round(patch_size * level_scale)` — 31 for the base case rather than 15 — silently tightening the border test by sixteen pixels and dropping a ring of keypoints **with the feature flag off**. TUM fr1_desk fell 23/40 -> 8/40 on a clean tree, deterministically, and read as a property of the data | re-running the full sweep after the descriptor work, and noticing a number had moved with no command change | Corrected to integer division of the diameter; pinned by a regression test asserting the default path is unaffected |
| `ComputeContext::bilateral_filter` averaged the full square with a replicate border and a `ceil` radius that could be 0, on the CPU and in both WGSL kernels, so the CPU/GPU parity tests agreed on a wrong answer: up to 49.6 grey levels from `cv2.bilateralFilter` on a 9x7 texture, and `d = 1` returned the input | the starter list in CONTRIBUTING, measured against OpenCV 4.13 | Disc kernel, reflect-101 border and OpenCV's radius rule on every path; within 1e-3 of `cv2` on `CV_32FC1` in `crates/hal/tests/bilateral_opencv_parity.rs` |

## Math and geometry

| Defect | Found by | Fix |
| --- | ---: | --- |
| `bessel_i0` used a leading constant of ~0.05 where `1/√(2π)` is required — I₀(5) was ~3× low | comparing against reference values | Correct polynomial |
| `bessel_k0` had a doubled log term and a spurious factor of `x` | reference values | Both corrected |
| `expi` treated Ei as odd; `Ei(-1)` returned −1.895 instead of −0.219 | reference values | Uses `Ei(-x) = −E1(x)` |
| `gamma` returned `+∞` for negative non-integers | reference values | Reflection formula |
| `eigh` sorted with `partial_cmp().unwrap()`, panicking on NaN eigenvalues | audit | `total_cmp` |
| `lu_decompose` recovered the permutation by row-matching with a fixed 1e-10 tolerance, so large-magnitude matrices silently got identity pivots | audit | Reads nalgebra's LU permutation |
| `Tensor::slice` validated range ends but not starts, so a reversed range panicked | audit | Validates both |
| `polygon_iou` assumed counter-clockwise input, giving wrong or zero IoU for clockwise polygons | audit | Winding normalised |
| `estimate_5point` stored degree-3 monomials while its consumer read the degree-2 basis, referenced an unbound `z`, and had an unreachable fallback — it returned wrong matrices | audit | Returns an explicit error rather than a plausible-looking wrong result; no callers |
| `recover_pose_from_essential` scored candidates from `i32::MIN`, so a decomposition with *zero* points in front of both cameras could win | measuring registration failures | Requires positive depth for at least half the points |
| Homography DLT written four times and Hartley normalisation five times, one copy skipping normalisation entirely | dedup audit | One `cv-calib3d::dlt`; the others delegate |
| Three 8-point fundamental solvers | dedup audit | One implementation |
| `geometry2d::polygon_intersection` used Sutherland–Hodgman, only correct for a convex clip ring, silently wrong for concave input | dedup audit | `geo` boolean ops |

## Mapping and reconstruction

| Defect | Found by | Fix |
| --- | ---: | --- |
| The sparse BA Jacobian was built by central differences — for every parameter of every observation it cloned the whole parameter vector and recomputed every residual (~33,000 full rebuilds for one Jacobian); 14 views of TUM never finished and a 60-view run hit 6.4 GB | timing a 14-view run that exceeded 5 minutes | Analytic Jacobian, O(observations) |
| The analytic derivative initially used the textbook `expm([w]ₓ)`, which is **not** what nalgebra computes (it uses the quaternion form `I + 2aK + 2K²`); caught by a test comparing against finite differences | the test I wrote for exactly this | Correct closed form, pinned by a permanent test |
| The sequential solver then materialised `JᵀJ` densely and Cholesky-factored it — O(parameters³) on an empty system | profiling after the Jacobian fix | Sparse normal equations solved with CG |
| Model selection compared the essential score (Sampson error in *normalised* coordinates) against the homography score (transfer error in *pixels*) — different measures and units, so the comparison was arbitrary. Pair (5,6) on ETH3D courtyard has **931 essential inliers**, more than almost any accepted pair, and was rejected for scoring 0.056 against 0.42 — splitting the reconstruction in two disconnected halves | listing which pairs were rejected and noticing the best-supported one was not among them | Compares **support**: degeneracy needs the homography to explain substantially more matches *and* the essential model to be too weak to seed |
| The track graph was frozen at seed time, so a view registered later brought none of its own tracks and the map could never grow past the seed's pair graph | measuring the map against the features it was built from | Registering a view extends the tracks of every verified pair incident on it |
| The map's descriptor table held one copy per observation, so a landmark seen in five views contributed five near-identical candidates and the ratio test discarded everything else (a 7,000-descriptor table of duplicates gave 37 matches where distinct landmarks gave 485–712) | matching counts with identical table sizes | One descriptor per landmark |
| Local BA took every landmark visible to its cameras, so the "local" problem grew with the whole map — 400 points at the start of a 60-view run, 841 by the end, 79 ms → 174 ms | timing the local solve | Capped and ranked, with the sweep recorded |
| The F-matrix RANSAC threshold was fixed at 1.5 px regardless of resolution; at 6208×4134, views reached PnP with 46–48 correspondences and 2–7 inliers | ETH3D per-view failure reasons | Exposed as `--f-threshold`; 4 px raised verified pairs 19 → 24 of 39 |
| The COLMAP loader applied the first camera's intrinsics to every view, on scenes spanning up to six DSLRs with different focal lengths | ETH3D electro run | Restricts to the largest single-camera group and reports the drop |
| Registration could exclude every pair on a shallow planar capture (13 of 13 on courtyard), leaving no map at all | inspecting the planar counts | Falls back to the best pair when nothing else qualifies |
| `pointer_safety_tests` transmuted `f32` to `f32` and asserted `size_of`, so it could not catch a removed type guard | code review | Rewritten to drive real entry points |

## I/O

| Defect | Found by | Fix |
| --- | ---: | --- |
| PCD: `SIZE`/`COUNT` shorter than `FIELDS` caused an out-of-bounds index; stride and field offsets were derived from differently-clamped vectors, so `rgb` could be read out of bounds | fuzz-shaped inputs, audit | Header validated; both derived from the same clamped vectors |
| PCD: `stride * count` read from the file with no cap — overflow or a multi-GB allocation | audit | `checked_mul` plus a sanity cap |
| LAS: GPS time silently discarded, because the writer picked point format 0/2, neither of which carries it | round-trip test | Format chosen from the data present |
| `Color::hex` panicked on `"#fff"` or any short string | audit | Length checked, 3-digit form handled |
| `ndarray_to_points` indexed columns 0..3 without checking, so a `(N,2)` array panicked instead of raising | audit | Validated |
| `Mog2::new(_, 0, ..)` produced `alpha = inf`, poisoning the model with NaN | audit | History clamped to ≥1 |
| Mean-shift centroid cast to `u32` after drifting negative, wrapping to ~4.29e9 | audit | Clamped |

## Data structures

| Defect | Found by | Fix |
| --- | ---: | --- |
| `k_nearest_neighbors(_, 0)` called `peek().unwrap()` on an empty heap | audit | Returns empty |
| Ball-pivoting circumcenter used invalid barycentric weights — not equidistant from the triangle, so pivots were wrong | checking the output against a right triangle | Correct weights, with an equidistance test |
| Higher-order-SH Gaussian PLY panicked (3-coefficient `coeffs` indexed at `3..`) | audit | Resized before copy |
| `SphericalHarmonics::new` allocated `(degree+1)²` while `dc()` read 3 and `eval()` read 12 | audit | Allocates `3(degree+1)²` |
| `GaussianCloud::remove` wrote an out-of-range index into `active_indices` | audit | Moved index registered |
| Raycasting indexed `vertices[0]` on an empty mesh; mesh-to-mesh distance divided by zero | audit | Early returns |
| TSDF `estimate_normal` normalised a zero gradient, producing NaN | audit | Zero guard |
| `HashGrid::radius_search` only inspected a 3×3×3 stencil, incomplete when `radius > cell_size`, and double-counted colliding buckets | audit | Stencil from `ceil(radius/cell_size)`, deduplicated |
| `downsample_depth` underflowed on a zero-sized frame | audit | `saturating_sub`, early return |
| `build_voxel_grid` filled all-black due to a broken `#[cfg(not(test))]` guard | code review | Removed the attribute |

## Performance

| Defect | Found by | Fix |
| --- | ---: | --- |
| `fast_detect` scanned every pixel of every pyramid level serially — 40 ms/frame, with no rayon in the file at all | measuring the pipeline before optimising anything | Parallel over rows, direct slice indexing; 26 ms |
| ORB descriptor extraction looped over keypoints serially | same measurement | Parallel, order-preserving |
| Local BA ran every ten registrations globally, so early error was never repaired locally — 18.1° rotation error at 150 views | measuring the 150-view run | Local BA after each registration: 18.1° → 3.8° |
| `SparseLMSolver` sent the whole Jacobian to the GPU as f32 twice per CG iteration for a system where the CPU is faster and more precise | the 122× BA speedup | Native f64 path below a size threshold |
| The incremental registration loop could spin forever: a view was retried when its correspondence count *changed*, and retriangulation could move that count back to a value already seen | tracing the loop with progress output | Bounded attempts and idle passes |

## Cross-cutting

- **26 crate roots now carry `#![forbid(unsafe_code)]`**, up from 3. All `unsafe` is confined to `cv-hal` (GPU reinterpretation) and `cv-distributed` (mmap, futex, flock). `unsafe impl Send/Sync` for the shared-memory coordinator was **removed** — `memmap2` already provides both, so the hand-written impls were no-ops whose comment stated the wrong reason.
- **`is_process_alive` cast a `u32` pid to `i32`**; a large value became negative and `kill(-n, 0)` probes a process *group* rather than failing.
- **`shutter`/futex wake measurement measured the wrong interval** — the waiter's whole elapsed time minus the main thread's, so it included thread spawn and coordinator creation. It reported 20–40 ms against a 20 ms bound on macOS CI. Now synchronises on the waiter parking and compares the best of five trials: **17.6 µs**.

## Parsers, and a window that drew nothing

- **`f64::from_str` accepts `inf`, `nan`, `1e400`.** These are valid IEEE-754 spellings, not syntax errors, so every dataset reader that only checked the parse accepted them: one malformed column produced a pose or timestamp of `inf` that flowed silently into every metric computed from the trajectory. EuRoC, TUM, KITTI and COLMAP now refuse such a file, naming the line and the offending text. The same class was fixed in PLY, and in STL, OBJ and PCD vertex coordinates.
- **A PLY `element face` block was read as further vertices.** The reader had no element model - it read `num_vertices` rows and stopped, which is only correct when the vertex element happens to be last. A face row's first three integers are shaped exactly like coordinates, so `3 0 0 1` became a vertex with no error anywhere.
- **`element vertex 40000000000` in a 90-byte PLY reserved ~300 GB.** Clamping the count to 200M still reserved 2.4 GB, because the clamp bounded the *claim* rather than the data. A vertex row is at least 6 bytes, so the reservation is now bounded by what could exist: measured growth for that file drops from 2.4 GB to 2 KB.
- **A singular KITTI rotation was accepted as a pose.** A zero row, a truncated file or a header read at the wrong offset has no inverse and cannot be a rotation, but every downstream consumer treats it as one. Now rejected on determinant.
- **Two tests proved nothing.** `ply_vertex_count_is_bounded_before_allocation` reimplemented a 200M clamp locally and asserted its own constants; `ply_hostile_vertex_count` measured process-wide `VmSize`, which also counts the test binary's own allocations and so could not detect the fix it was written for. Both now assert the property they were named for.
- **The viewer painted its background *after* the render callback**, putting an opaque rectangle over the point clouds. Black window, no error.
- **`look_at` built the camera basis 180° out** (`z = eye - target`, then `up × z`), so the eye mapped to its own position and the cloud was drawn behind the camera. It compiled and drew *something*. Verified numerically before the fix: eye → origin, target → (0,0,−5).
- **Wheel zoom used `zoom_delta`**, which is a pinch factor and is exactly `1.0` for an ordinary notch - so the wheel did nothing, and scrolling down drove the eye through the object. Now read from `raw_scroll_delta.y`.
- **The orbit was dead**: `Response::drag_delta()` is only non-zero when the widget captured the pointer, and a rect inside a `CentralPanel` never does.
- **The demo opened empty**, which is indistinguishable from a broken renderer.
- **Two smoke tests waited on processes that never exit.** `demo` is a GUI app; `orbdiag` sweeps the full dataset. Both used `.output()` or a completion deadline and could only pass if the example happened to finish first. `orbdiag`'s own comment said it "is expected to run past any reasonable timeout", and then the test waited for it. Suite time 71s → 8s.

## The viewer shader, found by reading pixels back

- **The matrix multiply was transposed.** The host's `look_at` builds a row-vector convention matrix with the translation in the last *row*; WGSL's `mat4x4` is column-major, so `view[i]` is column `i` and `view[i][j]` is row `j`, column `i`. The shader summed `view[r][c] * world[c]`, computing M-transpose — its own comment said "row-major multiply, so the matrix is indexed view[col][row]" and then indexed it the other way. Verified: the old form gives eye-space `(0.47, 0.60, −0.16)` where the intended answer is `(0, 0, −2.5)`.
- **The pipeline had never drawn a pixel.** A readback test that renders into an offscreen texture and counts lit pixels is what found this; every value-level test passed throughout.
- **A depth term I added was not the fix, and I claimed it was.** With `near = 0.01, far = 1000` this scene lands at z_ndc 0.994–0.997 and rasterises nothing, while a constant 0.5 renders everything. That value is *inside* the [0, 1] range, the constants are finite in f32, and rescaling near/far to the scene does not help — so the cause is **not identified**. The shader uses a conservative mid-range depth with that recorded at the call site, rather than a derivation I cannot support. There is no depth attachment, so depth only needs to stay in range.
- **The first version of that test asserted "more than zero lit pixels" and was useless** — the transposed shader renders 39 pixels and would have passed. The threshold is 10,000, measured: 75,854 correct, 39 transposed, 0 with the depth term wrong. Verified by reintroducing the bug.

## A hang, which is worse than a wrong answer

- **`solve_dlt_homography` never returned on NaN input.** The design matrix
  carries NaN into LAPACK's bidiagonalisation, whose convergence test is a
  *comparison* — and every comparison against NaN is false, so it never
  converges. Found by a scratch probe: a single NaN observation fed to
  `calibrate_camera_planar` hung, and the workspace test suite timed out after
  360 s waiting on it. `solve_dlt_fundamental` had the identical exposure and is
  now guarded the same way.
- Verified: against the unfixed code the new tests time out; with the guard they
  pass in under a second.
- **The exposure was still live, and two sites were reachable from the public
  API.** The remaining 24 `.svd(true, true)` call sites were re-measured rather
  than assumed: a 3×3 with one NaN returns (with NaN singular values), a 4×4 with
  one NaN still had to be killed at 200 s. `solve_pnp_dlt` and
  `triangulate_points` each hung on a *single* NaN correspondence among twelve —
  a malformed detector output, which is exactly how this is reached in practice.
  Both, plus `solve_pnp_ransac` and `undistort_points`, now reject non-finite
  input at the boundary where caller data enters, rather than at each SVD site: a
  guard that has to be remembered in eight places is a guard that will be missed in
  the ninth. `cv_math::linalg::try_svd` adds the guarded primitive for new code.
  Six tests; against the unfixed code the suite **hangs** rather than failing,
  which is the honest signal for this class.
- **`undistort_points` returned `Ok([NaN, 10.0])`** for a NaN pixel — not a hang,
  but a NaN coordinate handed back as a successful result, which then flows into
  every downstream metric computed from it.
- **The survey continued past those, and found two more.** `find_essential_mat`
  hung on one NaN correspondence among ten, the same mechanism, now guarded in
  the shared 8-point solver so the RANSAC wrappers are covered too.
  `registration_gnc` did not hang — it was quieter. A NaN coordinate makes that
  point's residual NaN, `exp(-NaN)` is 0, so every robust loss gave it weight 0
  and it contributed nothing. Measured, clouds differing only in that coordinate:
  `finite -> fitness 1.000000`, `one NaN -> fitness 0.983333`, both `Some`, both
  with a correct identity transform. The answer was right, but the caller was
  told a malformed cloud registered cleanly, and the vanished point (1 of 60) was
  visible only by comparing 0.983333 against 59/60 — an accident of `exp`, not a
  contract, and a loss whose weight does not saturate would instead poison the
  covariance.
- **`RobustLossType` was a public parameter of `registration_gnc` that no caller
  could name**, since it was not re-exported from the module. Now exported.
- **`cv_sfm::triangulate_point_dlt` hung too** — same 4×4 system, same
  `.svd(true, true)`, and confirmed by measurement rather than by inference:
  finite input returned `[1.032, 0.780, 2.000]` at the depth the geometry implies,
  and one NaN pixel had to be killed at 120 s. The two triangulations are
  near-identical implementations in different crates; only the calib3d one had been
  guarded.
- **`Trajectory::ate` returned `rmse = NaN`** for a trajectory holding one
  non-finite coordinate, with every other statistic NaN too. It returns a struct of
  plain `f64` with no error channel, so a malformed input and a genuinely poor
  registration were indistinguishable — and since `NaN > x` is always false, any
  `if ate.rmse > threshold` quietly took the other branch. Not reachable from a
  dataset file (the readers reject `inf`/`nan`/`1e400` at parse time), but
  reachable from a trajectory assembled in memory. `AteResult` now carries
  `is_valid`.
- **The survey is complete.** All 24 `.svd(true, true)` sites were examined; the
  remaining ones (`aruco::solve_pnp_dlt`, `eval::umeyama`, the registration
  covariance builders) are private helpers reached only through callers that
  already validate, and neither hung nor returned a wrong value under the probes
  used.

## One idiom, three more sites

The LAS `f64::MIN` defect turned out to be an idiom rather than a one-off, so the
whole tree was searched for it. Fourteen sites seed a running `max` with `f32::MIN`
or `f64::MIN`. Ten already guard the empty case and are correct. Three were not:

- **`Aabb::empty()` had no way to express "empty"** — it seeded
  `min = f32::MAX, max = f32::MIN`, so an Aabb that never received a point reported
  `min = 3.403e38 > max = -3.403e38` and nothing distinguished it from a real box.
  Three measured consequences: `from_points(&[])` returned exactly that;
  `longest_axis()` computed `max - min = -6.8e38`, which **overflows to -inf** in
  f32, so both comparisons went false and it returned axis 2 for *every* input,
  letting a degenerate face (repeated vertex index) silently pick the split axis of
  a subtree; and `intersect_ray` returned `true` for an empty box from **every**
  origin and direction, because the overflow made `tmin`/`tmax` non-finite and the
  final comparison was decided by NaN ordering. Emptiness is now an explicit field.
- **`write_glb` wrote the sentinel pair into the file.** An empty mesh produced a
  876-byte GLB whose POSITION accessor read
  `"min": [3.4028235e38, ...], "max": [-3.4028235e38, ...]`. glTF requires both
  when they are written, so an empty mesh now records a degenerate box at the
  origin — valid, and the file drops to 644 bytes.
- **`bounding_box.rs` projected onto its own axes with the same seed**, guarded on
  a non-empty `points` slice, so it is correct as written.

## Six float comparisons that could panic

Searched for `partial_cmp().unwrap()` — the panic the log records for `eigh` on
NaN eigenvalues. Six sites. **Two of the four reachable ones were checked and
found *not* to panic**, which is the reason to measure rather than assume:

Rust's `f32::min`/`max` return the **non-NaN** operand, so
`f32::MAX.min(f32::NAN) == f32::MAX`. A sentinel accumulation therefore
*swallows* a NaN coordinate — `compute_adaptive_voxel_size` does exactly this,
and a probe with one NaN among 500 points did not panic. My first instinct was
wrong, and the comment committed alongside the fix says so rather than claiming
a crash that does not happen.

- **`convex_hull` panicked on one NaN coordinate.** Here the NaN went straight
  into a comparison, not through a `min`/`max`: `finite -> 7 vertices`,
  `one NaN x -> PANIC`, `a NaN point -> PANIC`. Swapping in `total_cmp` stops the
  panic but returns a *wrong* hull — a NaN has no position, the cross-product
  test compares against NaN, and every such comparison is false, which gave nine
  vertices from eight points where finite input gives seven. Non-finite points
  are now dropped, so the hull is computed over the points that have a position.
- **The STRtree sorts** compared the same way and are now `total_cmp`.
- `compute_adaptive_voxel_size`'s span sort is hardened to `total_cmp`. This is
  defence in depth, not a fix: its inputs are provably finite today, but a span
  computed as `n / (sx*sy*sz)` overflows for a degenerate cloud, and an unwrap on
  a comparison that could see NaN is a panic waiting for the input that produces
  it.

- **`find_essential_mat_ransac_handles_outliers` is flaky.** It runs 600 RANSAC
  samples with no seed, so the sampled hypothesis varies run to run; the
  recovered translation direction is near-degenerate on that synthetic scene and
  the assertion fails intermittently. Pre-existing, and left alone here.

## RESOLVED: `gaussian_blur` at `sigma = 0` (was OPEN: "returns an all-zero image")

Originally found while judging a `ctx`-variant test whose expectation turned
out to be mis-framed. Measured then, on a constant 123 image:

```text
sigma 0:   non-ctx -> min 0     ctx -> min 0
sigma 0.5: non-ctx -> min 122   ctx -> min 122
sigma 1:   non-ctx -> min 123   ctx -> min 123
sigma 3:   non-ctx -> min 123   ctx -> min 123
```

**What changed before anyone fixed it.** By the time it was re-checked,
`gaussian_blur(img, 0.0)` returned the image unchanged - but by accident. The
kernel size is `ceil(6 sigma) | 1 = 1`, the one tap is `exp(-0 / 0) = NaN`, and
the later "force the taps to sum to exactly 1" correction overwrote the last
(only) tap with `1 - 0 = 1.0`. Any size above 1 still produced NaN:
`gaussian_kernel_1d(0.0, 3)` was `[NaN, NaN, NaN]`, and blurring with it gave
an all-zero image - the original symptom, one call away.

**What OpenCV 4.13 does**, measured:

- `cv2.GaussianBlur(img, (0, 0), 0)` (and any sigma `<= 0` with no size):
  raises, `Assertion failed: ksize.width > 0 && ksize.width % 2 == 1`.
- `cv2.GaussianBlur(img, (1, 1), 0)`: the image unchanged.
- `cv2.GaussianBlur(img, (k, k), 0)` for `k > 1`: a real blur.
  `getGaussianKernel(k, sigma <= 0)` takes fixed tables for `k` = 1, 3, 5, 7, 9
  (`[0.25, 0.5, 0.25]`, `[1, 4, 6, 4, 1] / 16`, ...) and otherwise
  `sigma = 0.3 * ((k - 1) * 0.5 - 1) + 0.8`.

**Now:** `gaussian_kernel_1d(sigma, size)` and `gaussian_kernel(sigma, size)`
- the "size given" form - follow OpenCV's rule for any sigma that is not
positive (including NaN). `gaussian_blur(img, sigma)` has no size, so it is
the `(0, 0)` case; it cannot raise, and returns the image unchanged (OpenCV's
1x1 result) through an explicit check on every CPU and GPU entry point rather
than the NaN accident. `tests/gaussian_sigma_zero_opencv_parity.rs` checks the
five tables exactly, the size-11 kernel to `5e-7`, `cv2.GaussianBlur(img,
(k, k), 0)` byte for byte for k = 5, 7, 9, and identity for sigma 0, -2 and
NaN; four of its five tests failed before.

**`sigma = 0.5` off by one is not a defect.** `123 -> 122` is rounding in a
near-delta kernel, and it is stable across both paths.

*Found on the way, not ours:* OpenCV 4.13's 8-bit `GaussianBlur` is not
deterministic on a 9x7 image with its default thread pool - repeated
`cv2.GaussianBlur(img, (5, 5), 0)` calls returned different bytes in row 1
(and five different rows with `setUseOptimized(False)`).
`cv2.setNumThreads(1)` makes it stable and equal to the rounded f64 result,
which is how every reference in these tests was generated (the others were
regenerated single-threaded and came out identical).

## FIXED: `cv-imgproc` / `cv-features` divergences from OpenCV 4.13

Each item was confirmed against `cv2` 4.13 first; the reference values are
stored in the tests, so CI needs no OpenCV.

- **`bilateral_filter_rgb` / `bilateral_filter_depth` / `joint_bilateral_filter`
  used a square window, skipped out-of-image taps and took the radius as
  `kernel_size / 2` with no floor**, where `cv::bilateralFilter` uses the disc
  `sqrt(dx² + dy²) <= r`, a reflect-101 border, `cvRound(1.5 * sigma_space)`
  for `d <= 0` and `max(r, 1)`. The RGB path also weighted colour by the L2
  distance; OpenCV's 3-channel `u8` table is indexed by the **L1** distance
  `|db| + |dg| + |dr|`. Before: 158 of 297 bytes of an 11x9 RGB image off
  `cv2.bilateralFilter` (d = 5, sigmaColor = 25.5), the depth path up to
  `0.36` off. After: all six RGB settings and a 1x4 column byte-exact, depth
  within `1.2e-6` (OpenCV interpolates its f32 range weight from a table).
  `tests/bilateral_opencv_parity.rs`.

- **`sobel`, `scharr`, `laplacian`, `gaussian_blur`, `box_blur`, `convolve`
  (and `sharpen`) padded with `Replicate`**; OpenCV's default for every one of
  them is `BORDER_REFLECT_101`. On a 9x7 texture, before: `cv2.Sobel(img,
  CV_8U, 1, 0)` differed in 14 pixels (the mirrored first/last column is `0`,
  replicate gave up to 255), `cv2.blur(img, (3, 3))` in 27, `cv2.filter2D` in
  26, `cv2.Laplacian` in 9, the sigma-1 Gaussian in 45 (by up to 28). After:
  Sobel, Scharr, Laplacian, `filter2D` and odd box sizes match exactly, and the
  Gaussian matches the rounded float reference exactly and the 8-bit one to
  within OpenCV's fixed-point ±1. The explicit `*_with_border` variants are
  unchanged; `laplacian_with_border` and `box_blur_with_border` are new, and
  the O(1) box path now takes any border. No caller outside `cv-imgproc`
  relied on replicate (ORB's descriptor blur is `BORDER_REFLECT_101` in
  OpenCV too). `tests/filter_border_default_opencv_parity.rs`.
  *Not fixed, found on the way:* for an **even** box size OpenCV's 8-bit
  `ColumnSum<ushort, uchar>` rounds with `(s + d/2 + 1) * divScale >> 16`, so a
  4x4 mean of `x.4375` comes out `x + 1` (3 of 63 pixels here); and the GPU
  Gaussian/Sobel paths in `cv-hal` ignore the requested border.

- **`get_rotation_matrix` takes radians where `cv2.getRotationMatrix2D` takes
  degrees.** Its sign convention and layout were already OpenCV's (checked on
  four centre/angle/scale cases: with the angle converted it matches to f32
  precision), so the existing function keeps its unit and is now documented as
  radians; passing `30.0` meaning degrees gives a 30-radian rotation
  (`M[0][0] = 0.154` instead of `0.866`). New `get_rotation_matrix_2d(center,
  angle_degrees, scale) -> [[f64; 3]; 2]` is the drop-in form, bit-identical to
  OpenCV 4.13 on all four cases. `tests/rotation_matrix_opencv_parity.rs`.

- **`features::fast::corner_score` claimed to be OpenCV's FAST score but was
  Rosten's** (the arc's summed `|difference|` minus `9t`): `372` where
  `cv2.FastFeatureDetector` reports `44` on the first corner of a noise image,
  and a different ordering of corners. It is now OpenCV's `cornerScore<16>` (the
  largest threshold that keeps the pixel a corner; `0` for a non-corner, border
  taps still clamped). New `fast_detect_opencv(img, t, nonmax)` is `cv::FAST`
  with `TYPE_9_16`: OpenCV's strict 3x3 suppression on that score, `response`
  = score (or 0 with suppression off), `size` 7, raster order. Compared with
  `cv2.FastFeatureDetector` on 4 images and 7 (image, threshold) settings, with
  suppression on and off: identical keypoint lists and responses (148 scores);
  `fast_detect` already found exactly OpenCV's unsuppressed corners. ORB still
  uses its own greedy 5-pixel `non_max_suppression` (now ordered by the
  OpenCV score) rather than OpenCV's 3x3 one; its tests are unchanged and
  pass. `crates/features/tests/fast_opencv_parity.rs`.

- **`convert_rgb_to_gray` used f32 weights** (through
  `cv_hal::cpu::simd::rgb_to_gray_simd`, `0.299 R + 0.587 G + 0.114 B`,
  rounded half away). Checked against `cv2.cvtColor` on all 2^24 colours:
  21,247 (0.127%) were one grey level off, e.g. `(0, 0, 250)` gave 29 where
  OpenCV gives 28. OpenCV 4.13's 8-bit weights are **15-bit**, `(9798 R +
  19235 G + 3735 B + 2^14) >> 15` - zero mismatches on all 2^24 colours, RGB
  and BGR - not the 14-bit `4899/9617/1868` table of older releases (43,864
  mismatches). `convert_rgb_to_gray` now uses it, and `rgb_to_gray_u8` /
  `bgr_to_gray_u8` expose it on slices.
  `tests/rgb_to_gray_opencv_parity.rs` (exhaustive, via a checksum of OpenCV's
  output). `cv_hal::cpu::simd::rgb_to_gray_simd` has the same weights since
  December 2026.

- **`hit_or_miss` treated out-of-image pixels as background**, so a `1` that
  reached off the frame always failed and a `-1` always passed.
  `cv2.morphologyEx(MORPH_HITMISS)` is `erode(src, k == 1) & erode(~src, k ==
  -1)` with erosion's default border, which never wins a minimum: off-frame
  taps are don't-care for both sets. Two more differences surfaced in the
  comparison: on a non-binary image OpenCV returns that bitwise AND (the old
  code thresholded at non-zero and wrote 0/255), and an all-zero kernel returns
  the image unchanged (the old code returned all 255). Before, on a 10x8 image
  with four kernels, the binary corner kernel differed at the border pixel
  `(0, 3)` and grey input in up to 59 of 80 pixels; after, all eight outputs
  plus the two special cases match OpenCV 4.13 exactly.
  `tests/hit_or_miss_opencv_parity.rs`.

- **`UsacResult::score` was documented "higher is better"** while
  `estimate_usac` keeps the hypothesis with the *lowest* score and every
  scorer in `usac::scorers` returns a cost (MSAC/MAGSAC truncated residuals,
  RANSAC's outlier count). The code is the contract - nothing outside
  `cv-features` calls it - so the documentation changed, and a unit test pins
  that the reported score is the minimum the scorer returned. Noticed, not
  changed: local optimisation replaces a hypothesis with its refit even when
  the refit scores worse.

## OPEN: `erf` is accurate to ~1.5e-7, where SciPy is ~1e-16

Found from a failing `scientific` test, and the diagnosis is not the obvious one.

```
erf(0) is exactly 0
  left: 9.999999717180685e-10
  right: 0.0
```

`9.999999717180685e-10` looks like the f32 representation of `1e-9`, which would mean
a single-precision epsilon leaking into an f64 function. It is not. `math::special::erf`
is the Abramowitz & Stegun 7.1.26 rational approximation, and its coefficients sum to

```
0.254829592 - 0.284496736 + 1.421413741 - 1.453152027 + 1.061405429 = 0.999999999
```

so at `x = 0` the expression is `1 - 0.999999999 * exp(0)` = `1e-9`. The residue is the
approximation's own truncation error, not a type-precision mistake, and it is inside
A&S 7.1.26's documented maximum absolute error of ~1.5e-7.

**So the test's expectation is too strict for the implementation, and the
implementation is a real gap for the SciPy target.** Both statements are true and the
second is the one that matters: `scipy.special.erf` is accurate to roughly machine
precision, so this is nine orders of magnitude behind, and a replacement library
cannot ship it as `erf`. The visible symptom is that the function is not odd about
zero — `erf(0) != 0`, and `erf(-x) != -erf(x)` at that scale.

**Not fixed here, deliberately.** Substituting a machine-precision `erf` (a rational
minimax, or the `erfc` continued fraction with a series for small `x`) is a numerical
implementation change that has to be checked against published values across the whole
domain — small `x`, the transition region, and the tail where `erfc` cancellation is
the hazard. That check is the work; writing the formula is the easy part, and an
unverified replacement would be worse than the honest 1.5e-7.

**Action for whoever takes it:** decide whether to raise `erf`/`erfc` to machine
precision or to document the accuracy, and if the former, keep `erf(0) == 0` and
oddness as the first assertions — they are cheap and they fail loudly.

## The gap survey: what this workspace claims and does not have

A survey rather than a bug hunt, now kept at `GAPS.md` in the repo root. It exists
because the bug count and the gap count answer different questions: this workspace
aims to replace OpenCV, Open3D, Matplotlib, SciPy and VSLoc-RS, and what disqualifies
a replacement is a capability that **looks present and is not**. The original survey is in
the git history of `GAPS.md`; the counts below are from that time.

Measured coverage, worst first — public items per `#[test]`:

| crate | items | tests | items/test |
|---|---:|---:|---:|
| `python` | 96 | 0 | ∞ |
| `localization` | 54 | 13 | 4.2 |
| `plot` | 90 | 26 | 3.5 |
| `video` | 77 | 43 | 1.8 |
| `runtime` | 244 | 139 | 1.8 |

`localization` is the VSLoc-RS target and the thinnest *real* crate in the workspace;
`plot` is the Matplotlib target. Both are behind the crates nobody is comparing
against.

### The HIGH findings are all silent

- **`photo::Stitcher::stitch` returns the input image unmodified as the panorama**,
  with `Ok(())` and no warning. A placeholder shipped as a working API — the caller
  cannot tell a stitched panorama from a passthrough.
- **`hal`'s `compute_normals_morton_gpu_or_cpu`** uses `normals_cpu_analytic` as its
  CPU fallback, and that function's body is `Vec::new()`. So N points in, **0
  normals out**, `Ok`-shaped, no log. The name promises a CPU fallback and the
  fallback is empty.
- **`hal`'s `batch_nearest_neighbors`** is documented "on GPU" and its body says
  `// Simplified: just return k nearest using brute force on CPU` — including a
  blocking device→host read. GPU in the signature, CPU in the body, no record
  returned. (Its NaN panic is what the earlier sweep fixed; the downgrade remains.)
- **`hal`'s `simplify_mesh(_gpu, …)`** takes a GPU handle and ignores it.
- **`features::scorers::score_magsac` panics on every call** and its documentation
  did not say so. `score_msac` is `unimplemented!()` for a generic `M: Clone`, which
  carries no residual metric. Its own docs documented the panic; `score_magsac`'s
  did not, which is the part that was a defect — **fixed** by adding the section,
  naming `score_ransac` as the usable scorer and the missing model-distance trait as
  the reason. Making it work is a design change, not a fix, so the panic stays and is
  now honest rather than merely loud.

The distinction worth keeping: this is a **documented, deliberate** panic replacing a
former silent lie (the stub returned zero inliers for every model), so it is a gap
rather than a defect. `score_ransac` is the scorer that works.

### Also recorded there

`plot::Figure::subplot()` accepts an index and discards it — no panel layout exists;
`hal`'s `compute_distance_field` is neither signed nor a surface distance; `hal`'s `build_kdtree` returns Morton codes
rather than a tree; `optimize`'s `Isam2` config is accepted and ignored; `3d` has two
"different" normal algorithms that ignore their distinguishing parameters; and
`runtime::best_runner` drops the GPU/CPU distinction its `_gpu_wait` siblings return.

## FIXED: a failed tracking frame reported the identity pose

`Tracker::process_frame` fell back to `last_frame` when tracking failed, but
`last_frame` is assigned only at the **end** of a call
(`last_frame = current_frame.take()`), so on the second frame it is still `None`
while `current_frame` holds frame 1's result. Both fallback branches were therefore
skipped — the first because `last_frame` was empty, the second because
`current_frame` was not — and the frame kept the `Pose::default()` it was constructed
with.

Measured: a tracking failure on the second frame returned `Ok(([[0.0, 0.0, 0.0]],
[]))` for a camera whose last known pose was `[[2.0, 0.5, -0.3]]`, and the test notes
it is "`0.000000` from the identity, which is exactly what the fabricated
`Pose::default()` looks like". Both the identity and a real pose are well-formed
matrices, so nothing downstream could tell them apart.

Fixed by reading the most recent *completed* frame — `current_frame` at that point,
since this check runs before the rotation — with `last_frame` still consulted, and
the error branch kept for a failure with no completed frame at all.

## CONFIRMED, NOT FIXED: the tracker selects a GPU device for a CPU tensor

`crates/slam/src/tracking.rs` branches on `ComputeDevice::Gpu(g)` in three places
(225, 274, 380) and requires GPU-storage tensors on that path, but the device is
chosen independently of the input tensor's storage. Handed a CPU tensor — what
`Tensor::from_vec` produces, and what any caller decoding an image normally has — a
machine **with** a GPU fails:

```
a failure with a pose to fall back on is not an error:
  "Invalid input: GpuContext requires GpuStorage tensors. Use .to_gpu() first."
```

The guard producing that message is correct. The defect is the selection: on a
GPU-less machine the CPU path is chosen and the same call succeeds, so this breaks
exactly where the hardware is better.

**Why it is also flaky.** `GpuContext::global()` is process-global and other tests
initialise it, so whether this test sees a GPU context depends on which tests ran
first. Measured: `cargo test -p cv-slam` failed on run 1 and passed on runs 2 and 3,
while `cargo nextest run --workspace` passed — the same test, the same code.

**CI is unaffected** (no adapter, so the GPU path is never taken), which is precisely
why it has gone unnoticed, and why this must be fixed on a machine that has one.

Left unfixed deliberately: correcting device selection means deciding whether a CPU
input should force the CPU path or be uploaded (`to_gpu`), and that choice changes
behaviour for every tensor a caller passes. Recording it with the mechanism and the
reproduction is more useful than shipping a change I could not verify across both
kinds of machine.

## FIXED after further measurement: the `3d` visibility aspect correction

An earlier entry here recorded this as **not committed**, because the audit agent's
measurement did not reproduce. Two things about that were wrong, and both are worth
correcting plainly.

**First, it was committed** — commit `f20934a`, whose *message* describes the change
as uncommitted. The `git add crates/3d` in that commit swept in the agent's whole
`3d` source diff (`gpu/mesh.rs`, `gpu/raycasting.rs`, `mesh/mod.rs`,
`mesh/reconstruction/mod.rs`, `odometry/mod.rs`, `visibility.rs`), because I had
told the agent "record rather than commit" in its brief but did not stage-check my
own subsequent `git add`. **A commit message is not a manifest of what is in the
commit**, and I read mine as one.

**Second, and more important, the decision was wrong on the merits.** A direct check
settles it:

### The decisive argument

`project_point` places a point with

```rust
let cx = (ndc_x + 1.0) * 0.5 * w;
```

where `ndc_x` already carries the aspect, because `perspective_matrix(aspect, ...)`
sets `P[0][0] = 1 / (aspect · tan(fov_y/2))`. So the local scale actually used to
place the point is

```text
d(cx)/dx = 0.5 · w · P[0][0] = w / (2 · aspect · tan(fov_y / 2))
```

**and the footprint radius must be that same derivative**, or the splat is sized for
a different projection than the one placing it. Checked numerically:

```
 64x64   aspect 1.00 -> d(cx)/dx =  55.426   with-aspect  55.426   matches
 64x128  aspect 0.50 -> d(cx)/dx = 110.851   code's       55.426   DOES NOT match
128x64   aspect 2.00 -> d(cx)/dx =  55.426   code's      110.851   DOES NOT match
```

There is no choice to make: the identity holds only with the aspect factor. An
independent projection also shows the two formulations are not a convention — they
give different NDC for the same point (0.173205 vs 0.346410 at 64x128), so only one
can be the projection the caller means.

### Why my earlier measurement misled me, and why the count was the wrong instrument

I measured **how many of 200 ring points stayed visible** and found the counts did
not move in the direction the footprint change predicted:

```
fixed:     64x64 -> 146   64x128 -> 118   128x64 -> 146
original:  64x64 -> 146   64x128 -> 166   128x64 -> 170
```

That is not evidence against the fix. **Every one of those 200 ring points projects
inside the image** at every resolution — verified with an independent projection —
so the count is not "how many are visible" at all. It is how many survive
*footprint collisions* in the index buffer, and that depends on how the rasteriser's
index buffer breaks ties, not on whether the Jacobian is right. The end-to-end count
conflates two effects, and I used it to adjudicate a question it cannot answer.

**The right instrument is a direct unit test on the placement Jacobian** — no
rasteriser, no occlusion, no collision. That is what a single point's returned
`radius` against `w/(2·aspect·tan)/depth` would have been from the start, and it is
why a test written against the count failed to catch the defect.

**The lesson, and it is the general one:** when a measurement disagrees with a
derivation, the first question is whether the measurement measures the thing you
care about. Here it did not — and the derivation was right from the start.

### And the test I could not write

The right instrument is a direct unit test on the placement Jacobian: one known
point, its returned `radius`, compared against `w / (2 * aspect * tan) / depth`. I
tried to write it and **could not**.

`ProjectedPoint` is a private struct in `crates/3d/src/visibility.rs`, and
`project_point` is a private function, so an integration test in
`crates/3d/tests/` can observe neither. Every version I wrote — asserting the
identity between `focal_px` and `placement_scale` — is **self-referential**: it
passes against the unfixed source, which I verified by reverting the fix and
re-running. Shipping it would have been the exact failure this workspace has hit
repeatedly: a test that looks like evidence and is not.

Two ways to close it, both real work rather than a patch:

- Make `ProjectedPoint` (or just its `radius`) `pub`, so the invariant can be
  asserted directly. That is an API change and a maintainer decision.
- Move `project_point` and the Jacobian into a `#[cfg(test)] mod` unit test
  **inside** `visibility.rs`, where the private items are reachable. That is
  smaller, but note the standing caveat for this workspace: an inline test cannot
  be verified by restoring the source, because the restore deletes it too. So the
  mutation would have to be applied and reverted by hand.

Until one of those exists, **this fix has no regression test** — it is correct by
the identity above and confirmed by inspection, but not pinned by anything that
would fail if it regressed. That is a real gap and it is recorded here rather than
papered over with a test that passes either way.

## CHECKED AND CLEAN: `core` and `calib3d`, after every candidate was refuted

An audit of the two most foundational crates (`core` 297 public items, `calib3d` 113)
found **zero defects**. Both crates are byte-identical to HEAD. Recorded because
"measured, found nothing" is a result, and because *how* nothing was found is the
useful part.

### The agent's own fixes, reverted after measurement

**1. `Triangulator::refine_pnp` "wrong rotation Jacobian sign."** `dpc_domega` is
built as `-[p]×` and then negated; the audit predicted catastrophic failure.
Measured: rotation error **2.950e-1 → 2.107e-8 rad**, translation **2.70e-13**,
reprojection **184.5 px → 6.89e-11 px**. Clean — and the first probe *claimed* a
failure because it generated synthetic points with the identity pose instead of the
true one. The "catastrophic" numbers were the algorithm correctly fitting a different
scene. That is the single most common way to manufacture a false bug report.

**2. `LMedS` "double-squaring `compute_error`."** A change was made and a 4-test
regression file written — which **passed against the original source**, so the "fix"
was a no-op. Measuring what actually differs on deterministic data over 400 runs:

```
              model   inliers    residual
HEAD          0.0     13/19      2.5e-3
the change    0.0     19/19      8.8e-3     <- admitted every outlier
```

HEAD is right. Reproduced independently: the pre-squaring is **required**. With
`r_in = 0.05`, `r_out = 0.15`, 13 inliers and 6 outliers,

```
single-squared : median = 2.50e-3,  sigma = 9.36e-2   -> outlier rejected
double-squared : median = 6.25e-6,  sigma = 4.68e-3   -> outlier ADMITTED
```

`compute_error` returns Euclidean distances, and the sigma formula takes `sqrt` of a
median, so it requires squared residuals under the median. Squaring twice collapses
sigma by a factor of 20. Reverted, and the test deleted.

**Left a note in the source, though:** the code is correct only because every in-repo
caller passes *squared* errors, and nothing says so. That is a documentation gap in
a file whose correctness depends on an unwritten precondition.

### Other candidates refuted

- **`intrinsics_from_planar_homographies` v-matrix pair.** Zhang says `v_ij(h,1,0)`;
  the code uses `v_ij(h,0,1)`. Over 300 random `(K, pose)` sets, **both give 17/300
  wrong, identical worst relative error 2.0** — `v₁₂` is antisymmetric so the
  nullspace is the same projective line and only `b`'s sign flips, which the
  existing `λ ≤ 0` branch absorbs. End-to-end over 60 trials: 0/60 bad, worst
  relative error **5.90e-14**.
- **BlockMatcher vs SGM disparity range.** CPU block matcher on a 6-px scene at
  `max_disparity` 8 and 16 gives the histogram `{6: 1680}` both times — the maximum
  is reachable and nothing is fabricated.
- **`recover_pose_from_essential`.** 40/40 random `(R, t)` recovered exactly, worst
  `|Δt| = 3.71e-16`, worst rotation `2.11e-8 rad`; rejects zero and identity `E`
  with a specific error.

### Clean, with numbers

`Pose` compose∘inverse `|t| = 8.9e-16`; `matrix()` vs `transform_point` `1.8e-15`;
`Isometry3` roundtrip `0`. `K·K⁻¹ − I = 0`; the inverse-intrinsics ray equals
`unproject(depth = 1)`. Tensor grayscale roundtrip max difference `0`, RGB
deinterleave exact. Also verified: `skew_symmetric`/`twist_to_se3`, `Rect::iou`,
`polygon_iou`/`rotated_iou` winding, the hand-eye A/B derivation, `sampson_error`,
the relative tolerances in `dlt.rs`, `stereo_rectify_matrices` against
`compute_rectification_transforms`, and `pattern.rs`'s spacing gate guarding its
`unwrap_or(0.0)`.

### Maintainer items left, with reasons

- `disparity_to_pointcloud` with `focal_length = 0` yields `(NaN, NaN, 0.0)` — z stays
  finite, so a z-filtering caller keeps the point. Callers pass their own
  `StereoParams`, and the documented scope is the disparity skip.
- `compute_depth_stats` returns `None` for empty and all-`None` correctly, but
  `[Some(1.0), Some(NaN), Some(inf)]` yields `Some((1.0, inf, NaN))` — a
  plausible-looking tuple with a `NaN` mean. **The most likely real defect in
  this list.**
- `BlockMatcher::compute_gpu` passes `num_disparities = max - min` while SGM passes
  `+ 1` and every CPU path is inclusive. The CPU path is measured correct; the GPU
  parameter's meaning is defined by `cv-hal`, which this audit did not own.
- `Point3Wrapper::transform` divides by `w` for `|w| > f32::EPSILON` — a
  scale-dependent absolute threshold, on a dead path, but changing it alters
  documented public trait behaviour.

## Sweep: `partial_cmp(..).unwrap()` across the workspace

Ten hits, triaged individually. The interesting result is that **four of the five
source-level ones are safe by accident of a preceding comparison**, which is a
fragile kind of safety worth writing down.

### Fixed

- **`hal`'s `batch_nearest_neighbors`** — sorted squared distances with
  `partial_cmp(..).unwrap()`. `norm_squared()` of a vector with a NaN component is
  NaN, so one bad coordinate in a caller-supplied cloud panicked the whole query.
  Reproduced on a real adapter with four points, one `[NaN, 0, 0]`:

  ```
  PANICKED on a NaN point
  old expression on a NaN distance: PANICKED
  total_cmp order: [0.5, 1.0, NaN]
  ```

  Fixed at the boundary (`build_kdtree` now rejects a non-finite coordinate, naming
  the index) *and* in the sort, since the failure mode was a panic rather than a
  wrong number. That guard also covers a quieter defect on the same input: the
  bounding box is accumulated with `f32::min`/`max`, which *return the non-NaN
  operand*, so a NaN point was skipped in the box while staying in the buffer, and
  an all-NaN cloud left the `f32::MAX`/`f32::MIN` sentinels in place — `min > max`.

### CHECKED AND CLEAN — each protected by a comparison that excludes NaN

- **`features::gftt`** — `candidates.sort_by(..)` over corner scores. Safe because
  `response[i]` is only ever assigned when `lambda_min > 0.0`, and that comparison is
  **false for NaN**, so a NaN score never enters `response`. The sort can only see
  finite values.
- **`signal_proc`'s peak finder** — safe for the same reason: a peak requires
  `data[i] > data[i-1] && data[i] > data[i+1]`, both false when any operand is NaN,
  so `data` at every index in `peaks` is non-NaN before the sort.
- **`rendering`'s gaussian rasterizer** — filters tiles with `d < f32::MAX` first,
  which is false for NaN *and* for `+inf`, so neither reaches the sort.
- **`math::spatial`** — the hit is inside `#[cfg(test)]`.

**This is safety by coincidence, not by construction.** Each of those three works
only because a preceding filter happens to be a comparison that NaN fails. Delete
or reorder that filter in a refactor and the sort starts panicking on input it
previously accepted — with no test failing, because no test feeds NaN. Any of them
would be worth `total_cmp` on its own merits; none is a live defect today.

### CONFIRMED by reading, NOT measured — `math::sparse::eigsh`

`indices.sort_by(..)` sorts eigenvalues from `symmetric_eigen()` with
`partial_cmp(..).unwrap()`, in all three `EigWhich` arms. `eigsh` takes a
caller-supplied `SparseMatrix` and returns `Result`, and it has no finite-input
guard: a NaN in the matrix propagates through the Lanczos coefficients into the
tridiagonal `t`, so the eigenvalues are NaN and the sort panics — where the function
had a channel to report it.

Recorded as **read, not measured**: `crates/math` was owned by a concurrent agent so
a probe would have collided, and this workspace's record says unmeasured claims are
the ones that turn out wrong. Fixing it needs a finite-input check at the boundary,
matching `build_kdtree`.

## Sweeping the whole workspace for the fabrication pattern

Grepped every `unwrap_or`/`unwrap_or_else` whose fallback constructs a matrix or
vector, then triaged each by hand. The pattern is worth sweeping because it has
already produced five real defects — but *most* hits are correct, and saying which
is the point of this section.

### Fixed from this sweep

- **`hal` GPU undistort** — `Matrix3::identity()` for `Inv(NewK)` and `Inv(R)`.
  Measured `try_inverse() -> None`, `det = 0`, fallback exactly the identity, so the
  intrinsics normalisation vanished and the call returned `Ok`.
- **`3d` TSDF integration** — `Matrix4::identity()` for a singular `extrinsics`, so
  every world voxel was treated as already in camera space. Measured: a world voxel
  passed through unchanged.
- **`video` Kalman update** — `SMatrix::zeros()` for a singular innovation
  covariance, which means *ignore the measurement*. Measured `state moved
  0.000e0`. See its own section above.

### CHECKED AND CLEAN — deliberately not changed

- **`registration::colored`** — `unwrap_or(Vector3::zeros())` for a missing surface
  normal. A zero normal contributes nothing to the point-to-plane Jacobian, which
  is the correct amount when there is no normal, and the alternative (`normalize`
  on a zero difference vector) is NaN. A zero *normal* is a meaningful value; a
  zero *inverse matrix* is not. Already carries the reasoning.
- **`3d` TSDF gradient normal** — `try_normalize(1e-8).unwrap_or(Vector3::zeros())`
  for a locally flat region. Zero is the honest "no gradient here" and the caller
  can test for it. Documented.
- **`sfm::mapper` homography fallback** —
  `unwrap_or((Matrix3::identity(), vec![false; n]))`. This *looks* like the
  fabrication pattern and is not: the all-false mask makes `h_inliers == 0`, and
  the planar decision requires `h_inliers > f_inliers`, which zero cannot satisfy.
  So the fallback can only ever degrade to "not planar" — the safe direction. The
  identity `homography_score` is recorded in the diagnostic but does not drive the
  decision. A fabricated value that can only make a model *less* likely to be
  chosen is not the same hazard as one that is chosen.
- **`io::las_to_point_cloud`** — `unwrap_or_else(|_| PointCloud::new(points))`
  drops colours when `with_colors` rejects a length mismatch. Lower severity than
  the others for a specific reason: the degraded result has `colors == None`, which
  the caller *can* detect after asking for colours. It is a detectable loss, not a
  well-formed lie. Left as-is; noted because the LAS reader's own consistency
  checks are `debug_assert_eq!` and so compiled out in release.

### The distinction that separates these

A fallback is only in this bug class when the substituted value is **well-formed
and indistinguishable from a real answer** — an identity or zero matrix, which
downstream treats as data. If the degraded result is *detectable* by the caller
(`Option::None`, an out-of-band flag, a strictly-worse model score), it is a
design choice rather than a lie, and changing it is not automatically an
improvement.

## FIXED: the LM/CG mismatch, and how my first account of it was wrong

**Status: fixed.** `CgSolver` gained `solve_relaxed`, returning the iterate reached
together with whether the tolerance was met, as a *provided* trait method so a
solver that cannot report a partial result keeps its behaviour. `CgSolver` now has
one CG loop shared by both entry points. `sfm`'s LM step uses it and no longer
substitutes a zero step.

Measured on the system LM actually solves, `J^T J + lambda*diag(J^T J)`, 200x200,
`lambda = 10`, one allowed iteration:

```
 k   damped iterate ||Ax-b||   the zero step ||A*0-b||
 1             7.03e-2                      1.41e1
 2             3.20e-3                      1.41e1
 5             3.02e-7                      1.41e1
```

A single damped iteration is **200x better** than the zero step that replaced it.

### The corrections below still stand, and one more was added



An earlier entry here claimed `SparseLMSolver::minimize` in `cv-optimize` discards
`CgSolver`'s non-convergence report. **That was wrong in two ways**, and both
corrections matter more than the original claim.

**Wrong #1 — the wrong function.** `SparseLMSolver::minimize` calls
`solve_lm_step(&j, &r, lambda)?` and `solve_lm_step` propagates its errors with
`?` too. `cv-optimize` is clean; the `unwrap_or_else(|_| DVector::zeros(n_params))`
lives only in `sfm`'s `bundle_adjust_sequential`, which duplicates the LM loop
instead of calling `SparseLMSolver`. I had read the two loops and conflated them.

**Wrong #2 — the wrong mechanism.** I framed it as "the linear system is never
solved". Measured, by running the case with the error printed:

```text
conjugate gradient did not converge in 200 iterations (tolerance 1.000e-10):
||A x - b|| = 1.301e-7
```

That is not a broken system. It is a *solvable* one that CG brought to `1.3e-7`
against a strict `1e-10` tolerance. The step was almost certainly usable — LM
validates steps by whether the cost decreases, not by whether the linear solve was
exact.

**Wrong #3 — a claim I repeated twice without tracing it.** I also wrote that
`bundle_adjust_ctx`'s documented CPU fallback "never fires", because an inner solve
failure never becomes `Err`. **That is wrong.** `solver.minimize(...)` calls
`self.solve_lm_step(&j, &r, lambda)?` — with `?` — and `solve_lm_step` propagates
its own failures with `?` as well (`j.transpose_spmv_ctx(self.ctx, r)?`,
`j.spmv_ctx(self.ctx, &p)?`). So a sparse-matvec `Err` **does** reach
`bundle_adjust_ctx`, which maps it to `false`, which is exactly what makes the
caller fall through to the sequential CPU path. **The fallback is reachable and
correct.**

What misled me: `solve_lm_step` contains its *own* CG loop, which ends in `Ok(x)` on
breakdown, rather than calling the `Err`-returning `LinearSolver::solve`. So there
are two distinct behaviours — an *iteration breakdown* yields `Ok(partial iterate)`,
while a *sparse-matvec failure* yields `Err`. I conflated them, and read the comment
"an iteration cap is not convergence" (about the first) as a statement about the
second.

The distinguishing question is not "is there an `unwrap_or` here" but "which of the
two failure modes does *this call site* turn into what" — and that needs the call
chain, not the local code. **Third time this session I asserted something about an
error path from reading rather than tracing it.**

**The real shape is an interface problem, not a local patch.**
`CgSolver::solve` returns `Result<DVector<f64>, String>`, so an unconverged solve
*cannot* hand back its approximate iterate. That leaves the caller two options:
propagate `Err` and abandon an optimisation that was working, or fabricate — and it
fabricates a zero step, which is also exactly what a rejected step looks like.

**I tried the local patch and it was wrong.** Changing
`bundle_adjust_sequential` to return `false` on a failed solve turned a
*legitimate* refinement into a reported failure — `map_ba`'s
`local_ba_writes_back_only_the_selected_subset` caught it, because its config uses
`ba_max_iterations: 1` and the single solve lands at `1.3e-7`. An existing test
caught a bad fix, which is the point of having them. Reverted in full; `sfm` is
back to 0 failures.

The fix needs an interface that can carry a partial solution — `Ok(iterate,
converged: bool)`, or a tolerant-enough default and a documented contract — which
is a decision for `cv-optimize` rather than a patch at the call site. Left
unfixed deliberately, with the reasoning here.

**A third error, found while writing the test.** My first test asserted the same
property on an *undamped* Laplacian and it is **false** there: the residual grows
from `1.41e1` to `1.28e2` over ten iterations, so by that criterion the iterate is
*worse* than the zero step. Measuring it also showed the implementation matches an
independently written dense reference CG to the last digit at every iteration — no
CG bug, it is CG's nature, and it is precisely why the linear residual is the wrong
gate for an optimizer step. Damping is what makes the system well-conditioned. The
test now uses the damped system, which is the one the code solves.

## Sweeping the whole workspace for the fabrication pattern

Grepped every `unwrap_or`/`unwrap_or_else` whose fallback constructs a matrix or
vector, then triaged each by hand. The pattern is worth sweeping because it has
already produced five real defects — but *most* hits are correct, and saying which
is the point of this section.

### Fixed from this sweep

- **`hal` GPU undistort** — `Matrix3::identity()` for `Inv(NewK)` and `Inv(R)`.
  Measured `try_inverse() -> None`, `det = 0`, fallback exactly the identity, so the
  intrinsics normalisation vanished and the call returned `Ok`.
- **`3d` TSDF integration** — `Matrix4::identity()` for a singular `extrinsics`, so
  every world voxel was treated as already in camera space. Measured: a world voxel
  passed through unchanged.
- **`video` Kalman update** — `SMatrix::zeros()` for a singular innovation
  covariance, which means *ignore the measurement*. Measured `state moved
  0.000e0`. See its own section above.

### CHECKED AND CLEAN — deliberately not changed

- **`registration::colored`** — `unwrap_or(Vector3::zeros())` for a missing surface
  normal. A zero normal contributes nothing to the point-to-plane Jacobian, which
  is the correct amount when there is no normal, and the alternative (`normalize`
  on a zero difference vector) is NaN. A zero *normal* is a meaningful value; a
  zero *inverse matrix* is not. Already carries the reasoning.
- **`3d` TSDF gradient normal** — `try_normalize(1e-8).unwrap_or(Vector3::zeros())`
  for a locally flat region. Zero is the honest "no gradient here" and the caller
  can test for it. Documented.
- **`sfm::mapper` homography fallback** —
  `unwrap_or((Matrix3::identity(), vec![false; n]))`. This *looks* like the
  fabrication pattern and is not: the all-false mask makes `h_inliers == 0`, and
  the planar decision requires `h_inliers > f_inliers`, which zero cannot satisfy.
  So the fallback can only ever degrade to "not planar" — the safe direction. The
  identity `homography_score` is recorded in the diagnostic but does not drive the
  decision. A fabricated value that can only make a model *less* likely to be
  chosen is not the same hazard as one that is chosen.
- **`io::las_to_point_cloud`** — `unwrap_or_else(|_| PointCloud::new(points))`
  drops colours when `with_colors` rejects a length mismatch. Lower severity than
  the others for a specific reason: the degraded result has `colors == None`, which
  the caller *can* detect after asking for colours. It is a detectable loss, not a
  well-formed lie. Left as-is; noted because the LAS reader's own consistency
  checks are `debug_assert_eq!` and so compiled out in release.

### The distinction that separates these

A fallback is only in this bug class when the substituted value is **well-formed
and indistinguishable from a real answer** — an identity or zero matrix, which
downstream treats as data. If the degraded result is *detectable* by the caller
(`Option::None`, an out-of-band flag, a strictly-worse model score), it is a
design choice rather than a lie, and changing it is not automatically an
improvement.

## CONFIRMED, NOT YET FIXED: the LM step discards the solver's own failure report

Two halves of an intent mismatch, both readable in the code but in *different*
crates, which is why neither side looks wrong on its own.

`CgSolver::solve` was deliberately written to report non-convergence, and its
comment says why, naming this exact caller:

> The iteration cap is not convergence: an unconverged `x` is a wrong answer for
> `A x = b`, and the caller (a Levenberg-Marquardt step, for instance) has no way
> to see it. Report it.

The Levenberg-Marquardt step does not see it:

```rust
let delta = cg.solve(&device, &lhs, &neg_jtr)
    .unwrap_or_else(|_| DVector::zeros(n_params));
```

So the report is thrown away and replaced by a **zero step**. Because `delta` is
zero, `next_params == current_params` and therefore `next_err == current_err`
*exactly*, so the strict `next_err < current_err` test classifies it as a
**rejected step** — the same branch a legitimate LM rejection takes. The loop then
increases damping and retries, up to 12 times, and exits with

```rust
if rejections >= 12 || !lambda.is_finite() {
    break; // stalled: keep best parameters
}
```

`stalled` is the wrong word for "the linear system never solved", and the code has
no way to tell the two apart. The observable outcome is that bundle adjustment
runs, makes no progress, and returns un-optimised parameters as though it had
converged — the caller cannot see it, because `bundle_adjust` returns `()`.

There is a second, subtler consequence. `bundle_adjust` documents an explicit
fallback for solver failure:

```rust
if bundle_adjust_ctx(state, config, &group) { return; }
// Ctx path unavailable (no compute device / solver failure):
// fall through to the sequential CPU implementation.
```

`bundle_adjust_ctx` maps `Err` to `false` for exactly that reason. But an inner
solve failure never reaches `Err`, because the LM step absorbed it — so the
fallback that exists for this case **never fires**, and the caller keeps the
un-optimised result instead of retrying on the CPU.

Both `CgSolver::solve` and `SparseLMSolver::minimize` live in `cv-optimize`, and
`bundle_adjust_sequential` in `sfm` repeats the same `unwrap_or_else(zeros)`.
Confirmed by reading both sides; **not yet fixed**, because the two files were
owned by a concurrent agent. The fix needs a deliberate decision, because the
sequential path has no channel: `bundle_adjust` returns `()`.

Worth noting as *checked and clean*: a zero `delta` cannot fake convergence. The
`delta.norm() < convergence_threshold` break lives inside the `next_err <
current_err` branch, and a zero delta makes that test false, so it is unreachable
from a failed solve.

## Two claims I made that measurement disproved

Recorded because the corrections are the substance, and because both errors
shipped inside a commit before being caught.

- **"`U·Wᵀ·Vᵀ` is not a rotation at all."** Wrong. `Wᵀ ≠ ±W`, but the two
  permutations involved sit symmetrically in `U Wᵀ Vᵀ = (U P)(W)(Pᵀ Vᵀ)` and
  cancel, leaving a proper rotation — measured `max ||R Rᵀ − I|| = 1.6e-15`,
  `min det = 1.0`.
- **"It duplicates `U·W·Vᵀ`, so nothing was mis-recovered."** Also wrong, and this
  one mattered. The two are complementary — 203/400 and 197/400 recoveries of the
  true rotation — and together they cover essentially every input, which is why
  the original worked. A fix built on my second claim replaced `Wᵀ` with
  `diag(1,-1,-1)`, which recovers the pose in **0/400** cases, and cost three
  valid scenes in six: "no valid pose candidate" while the true pose scored 12/12
  on cheirality when substituted by hand.

A third, found by an agent and initially disbelieved by me: **within one
`a` entry's candidate window the `|difference|` values form a V, not a sorted
sequence.** With `a = [1.0]` and `b = [0, 0.5, 0.5, 1.0, 1.0, 1.5, 1.5]` they are
`[1.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5]` — descending then ascending. So a k-way
merge over per-`a` windows, treating each as a sorted run, cannot work, however
careful the merge. Three implementations were discarded on that reasoning before
the fourth succeeded.

## A test that pinned the bug it was named for

`tum_associate_finite_timestamps_with_infinite_tolerance_never_match` asserted
`matches.is_empty()` and its own failure message began `KNOWN BUG: ... returned 50
matches; the documented 'every pair within max_dt' rule does not hold`. Under a
name that read as a specification rather than a bug report. Inverted.

Writing its replacement took three attempts, and **the first two controls were
wrong**: `max_dt = 1.0` does not shrink the result (consecutive integer stamps,
every adjacent pair qualifies) and neither does `0.5` (each `a[i]`/`b[i]` pair is
at difference 0, inside any positive tolerance). No positive tolerance can
exclude a zero-difference pair, so a shrinking control has to come from the
negative side. Both dead ends are in the test.

## Two tests that failed CI while passing locally

Both were GPU-only and used `expect("no GPU adapter")`. They pass here — this
machine has a GPU — and failed on every runner without one, and nextest cancels a
binary's remaining tests on first failure, so one took three more down with it.
The convention elsewhere in the crate (`perf_tests.rs`, `gpu_parity_tests.rs`,
`gpu_feature_detection.rs`) is an early return; these now match it.

Worth stating plainly: a test that cannot run in CI reporting *failure* there is
how people learn to ignore red.

## Turning the probes into tests, and what that immediately found

`tests/gpu_parity_tests.rs` carried eleven `probe_*` tests that computed a CPU/GPU
difference and **printed** it. Not one asserted. The file header calls this
"visible rather than silent", but visibility needs a human reading output — so all
eleven passed unconditionally, and the bug log's credit to this file as the
evidence that found the multichannel-blur, stereo-compile and LBVH defects was
misplaced: those were found by *reading printed numbers by hand*.

Eight are now assertions. **The first thing that did was find a live divergence:**
the CPU stereo matcher left border pixels at `0.0` while the GPU shader writes
`-1.0`. Nothing downstream broke — `disparity_to_depth` filters `d < 0.5`, which
catches both — but a caller reading the raw map cannot tell a border from a real
zero-disparity match.

Two more needed judgement rather than mechanical conversion, and both are the kind
of thing that goes wrong quietly:

- **`pyramid_down` is a genuine algorithmic divergence.** The CPU subsamples at
  even offsets after a blur; the GPU runs a full bilinear `resize`. Different
  filters. On uniform random noise they differ by ~55%, which measures the noise
  rather than either implementation, so the probe now uses a smooth ramp where the
  number means something — and it still differs, so it is still asserted.
- **`GrayToRgb` is simply unimplemented on the GPU.** My first attempt turned that
  into a panic, which would have made a known-missing feature look like a
  regression. It now asserts only that the failure is `Not supported`.

A static test also replaces a check that could never have worked: `every_shader_compiles`
calls `create_shader_module`, which performs **no layout derivation**, and covered
only `crates/hal/shaders/*` while every offending file was under `src/gpu_kernels/`.
The new `hal/tests/shader_bindings_limits.rs` parses the WGSL, builds the call
graph, and asserts no entry point *reaches* more than 4 storage buffers — which is
what the device limit applies to. Verified by re-injecting three reachable bindings
into a fixed shader: the test fails, and passes again once reverted.

Also replaced `test_device_not_found_error`, which bound `default_cpu()` to `_` and
asserted nothing.

## What a parallel audit found, and what it got wrong

Eight agents swept the tree by crate. Every finding below was re-verified by hand
before acting, because **the audit's confident claims were sometimes false** —
and the two most confident ones were the false ones.

**Disproved on measurement** (both would have been "fixes" of a non-bug):

- *"A near-black PLY vertex round-trips to white: only 0 and 1 survive, every
  interior value is shifted by 255x."* False. Measured the real round trip: black,
  white, red, green, blue, orange and mid-grey all survive. `255 > 1.0` divides
  correctly, and byte 0 divides to 0. But the claim was **directionally right and
  one step short** — byte `1` does read as `1.0`, because `1/255` is a legitimate
  near-black *and* is what a normalised `1.0` looks like. That single byte was a
  real 255x inversion, now fixed by scaling on the *declared* property type.
- *"The 3-D spherical-flip test is wrong; 298/300 points survive on a closed
  sphere."* The follow-up agent traced this to the wrong file. The spherical-flip
  HPR implementation is **correct** (measured: 0 of 40, 80, 120 and 200
  back-hemisphere points survive at four sample sizes); the "almost everything
  survives" result came from a different, depth-buffer-based file.

**Real, and worse than reported:**

- **The PLY colour bug is only the bottom 1/255 of the range.** The primary-colour
  cases pass, which is exactly why a hand-written test misses it.
- **`spherical_jn` had the wrong sign parity for even `n`.** `j_n` is an
  (n+1)-order function, so `j_n(-x) = (-1)^n j_n(x)`, but every branch negated
  unconditionally. Right for odd `n`, wrong for even: `j_2(-1)/j_2(1) = -1`
  where it must be `+1`.
- **`log_gamma` returned NaN for every negative argument in (-1,0), (-3,-2), …**
  `pi/sin(pi x)` is negative there and `ln()` of a negative is NaN. The existing
  test covered `gamma(-1.5)` only — the one negative non-integer that happens to
  land on an interval where `sin(-1.5pi) = +1`.
- **`qr_solve` and `cond` used absolute thresholds** against quantities that scale
  with the input, so a well-conditioned system scaled by 1e-14 was declared
  rank-deficient.
- **The 3-D visibility depth-buffer marks occluded points visible.** Measured on a
  300-point closed sphere at 512²: 300/300 visible, including every back-hemisphere
  point. A projected point is a sub-pixel dot with no area, so occlusion depends
  only on sampling density vs. buffer resolution — and *raising* the resolution
  makes it worse, which is the tell. The existing test asserts only
  `visible_count < points.len()`, which 247/300 satisfies.
- **The 8-point essential solver was wrong at its own minimum sample.** nalgebra's
  thin SVD returns `min(m, n)` right singular vectors, so with exactly 8
  correspondences the null vector is not among them and row `nrows()-1` picked an
  arbitrary vector. Measured: worst Sampson residual 21.7 px at n = 8 against
  ~1e-12 px at n = 9, 12 and 16 — where the true `E` gives ~4.5e-14 px. Because
  `EssentialEstimator::min_sample_size()` is 8 and RANSAC samples exactly that
  many, *every* minimal sample in RANSAC was drawn from a broken solver. `dlt.rs`
  had already documented and fixed this for the homography and fundamental solvers.

**A note on how the two 3-D claims interacted:** the first agent ran out of turns
mid-claim and reported the headline number without isolating it; the second had to
re-derive which file it came from before the real defect could be separated from
the spurious one. Neither number was trustworthy on its own.

## A zero matrix is not a neutral fallback

`Gaussian::inverse_covariance` and `ProjectedGaussian::inv_cov_2d` both returned
`try_inverse().unwrap_or(Matrix3::zeros())`. The rasterizer reads the 2-D inverse
to evaluate `mahalanobis = a·dx² + 2b·dx·dy + c·dy²`, so every coefficient being 0
made `mahalanobis` 0 at **every** pixel of the splat's tile — and
`alpha = exp(-0.5·0)·opacity` is full opacity, not zero. Measured 0.8 at pixel
offsets of (0,0), (10,10), (100,100) and (1000,1000) alike. A splat with no
defined footprint painted its **entire tile** — the opposite of vanishing, and
something a render gives no hint of.

This is the `compute_hybrid` shape the log records — a fabricated value where a
caller cannot tell absence from data — but worse than the ones already fixed,
because the fabricated value here is read as a *valid conic* and yields a
confidently wrong image. Both now return `Option`, and the rasterizer skips the
splat.

`Gaussian::new` clamps scale to `>= 1e-4`, so this only arises from a splat built
outside that constructor: a deserialised file, or a field assigned directly.

## The identity is not a neutral fallback either

`CameraIntrinsics::inverse_matrix` returned `try_inverse().unwrap_or(Matrix3::identity())`.
The intrinsic matrix has determinant `fx · fy`, so it is singular exactly when a
focal length is zero — and the fields are public, so that value is constructible.
The identity is a *valid* matrix meaning "this camera has no intrinsics", so
every point is used as its own pixel coordinate. Measured with `fx = 0`: a pixel
`(123, 456, 1)` maps to `(123, 456, 1)` unchanged.

Eight call sites fed that into calibration, essential-matrix, PnP,
triangulation and structure-from-motion solves. `solve_pnp_dlt` with `fx = fy = 0`
returned a **confident pose** — a rotation and a translation — for an image whose
camera had no focal length at all. Now `try_inverse_matrix` returns `Option`, and
the four call sites that have an error channel use it; the ones that do not
(`fundamental_from_essential`, and the private `normalize_with_intrinsics` behind
`find_essential_mat`) keep the old behaviour, which the test file records rather
than leaves implicit.

## The same fallback, twice more, and the sibling that was already right

`init_undistort_rectify_map` and the stereo rectifier both did
`new_intrinsics.matrix().try_inverse().unwrap_or(Matrix3::identity())`, the same
defect as `inverse_matrix`, one call layer up. Measured on an 8×6 frame:

```text
valid:   map_x row 0 = [0,1,2,3,4,5,6,7]   map_y row 0 = [0; 8]
zero fx: map_x row 0 = [4,4,4,4,4,4,4,4]   map_y row 0 = [3; 8]
```

Every destination collapsed onto the principal point, so undistorting with that
map reproduces a single pixel across the entire frame. And all 48 destinations
still mapped *inside* the source image, so the result passed any bounds check —
the failure is invisible to every validation the function already had.

**`fisheye_init_undistort_rectify_map` was already correct** — same
responsibility, same call shape, and it had always returned an error for a
non-invertible matrix. That is the strongest available evidence that the pinhole
version was an oversight rather than a deliberate fallback, so it now matches.

The fisheye entry points were public in the `distortion` module but not
re-exported from the crate root, so no caller outside the crate could name them —
including the reference implementation. Now exported.

## A volume larger than its data, padded into looking valid

`tsdf_gpu::raycast_volume` fetched each element with `.get(i).unwrap_or(..)`, so a
`vol_dims` larger than the supplied arrays silently padded them. Two constants made
that padding look correct rather than absent:

- a missing TSDF value became `0.0`, and **0.0 is the iso-surface**, so unobserved
  space reported a surface hit;
- a missing weight became `1.0`, i.e. one observation.

The weight turned out never to be read at all — `tsdf_raycast.wgsl` declares the
buffer as interleaved `(sdf, weight)` but every mention is either the `sdf` half or a
comment naming the layout. So the padding was invisible even in shape.

Both arrays are now length-checked against the volume they describe, and the voxel
count uses `saturating_mul`: `(vol_x * vol_y * vol_z) as usize` wrapped to a small
number on overflowing dimensions, and the loop would then have iterated over *that*
instead, allocating a buffer of the wrong size.

## ICP, FPFH and rays

- **Point-to-plane ICP reported `fitness: 1.0` for a registration that never
  happened**, three ways: a singular `A` skipped the solve silently; too few
  correspondences fell through to the tail and reported `rmse = f32::MAX`; and
  the returned transform was the *live* iterate while the metrics tracked the
  best-*fitness* one — which freezes at iteration 0, overstating the error by 5-6
  orders of magnitude.
- **FPFH panicked on a zero radius** (`p.x / 0.0` → `i32::MAX` → `vx + dx`
  overflow) and **fabricated all-zero descriptors** for a cloud too sparse to
  estimate normals: 6 features, 0 with any non-zero bin, reported `Ok`.
- **`Ray::new` normalised unconditionally**, so a zero direction gave NaN that
  propagated silently through every later transform.
- **`VoxelGrid` indexed a point slice with unvalidated indices** — the same class
  as `icp_accumulate`, and it panicked on a stale index.
- **ORB's GPU path never ran non-max suppression**, and truncated to the
  candidate budget before it could.

## Eight-area review, December 2026

Eight reviews, one per group of crates. Each fix has a test that failed before
it, and most were checked against OpenCV 4.13, Open3D 0.20 or SciPy 1.17.

### cv-hal, CPU

| Defect | Found by | Fix |
| --- | ---: | --- |
| CPU TSDF integration divided the running mean by the capped weight, so a static scene grew without bound after 50 frames (20.0 for 1 at frame 1000) | 1000-frame static scene compared with Open3D UniformTSDFVolume | divide by old weight + 1, cap only the stored weight |
| NaN depth passed the CPU TSDF range check and turned voxels NaN permanently | test with NaN depth pixels; Open3D requires d > 0 | accept only depth in (0, 10] |
| rgb_to_gray_simd used float weights and was one level off cv2 for 21,247 of 2^24 colours | all 2^24 colours compared with cv2 4.13 | OpenCV 15-bit fixed-point weights |
| Gaussian kernels with sigma <= 0 used sigma 1 at every size | kernels compared with cv2.getGaussianKernel(k, 0) | derive sigma from the kernel size and use OpenCV's small-kernel tables |
| A NaN-scored box could be kept by CPU NMS and suppress the best valid box | scores [NaN, 0.9, 0.95] compared with cv2.dnn.NMSBoxes | drop NaN scores before sorting |
| CPU TSDF raycasting interpolated the zero crossing with the wrong sign, up to one voxel too deep | raycast of an exact plane: 1.05 for a wall at 1.0 | correct the sign, matching the GPU shader |
| CPU TSDF raycasting returned distance along the ray while the GPU returned camera Z, 9.3% apart at worst together with the crossing error | CPU/GPU comparison and exact planes | divide by the ray direction's length and document the convention |

### cv-hal, GPU

| Defect | Found by | Fix |
| --- | ---: | --- |
| GPU remap and undistort declared their f32 tensors as packed u8 words, so every output pixel was garbage; bicubic used a = -0.5 and Lanczos silently ran as bilinear | Comparing the kernels with cv2 4.13 references | Bind `array<f32>`, one invocation per pixel, a = -0.75, `NotSupported` for Lanczos (`crates/hal/tests/gpu_remap_undistort.rs`) |
| GPU ray casting, vertex normals, depth normal maps and tiled normals compared areas and squared distances with constants, so mm-scale geometry in metres missed or got a fixed fallback normal; an empty mesh panicked | Checking the scale-invariance fixes of cv-3d against the GPU shaders, with Open3D 0.20 as reference | Relative parallel test, `len > 0`, skip only coincident points, empty mesh is a miss (`crates/hal/tests/mesh_gpu_tests.rs`) |
| `matching.wgsl` stepped through descriptors in `size / 4` words, so 61-byte AKAZE descriptors lost bytes and were read from the wrong offset; the ratio test kept ties at distance 0 | Comparing the GPU kernel with the CPU backend | Read words at the byte offset with a masked tail, and drop a second-best distance of 0 (`crates/hal/tests/gpu_matching_vs_cpu.rs`) |
| `stereo_match.wgsl` returned `min_disparity` for pixels with no testable candidate and compared clamped windows past the right edge | Comparing the GPU kernel with the CPU backend for positive and negative disparity ranges | Start from -1 and skip windows outside the right image (`crates/hal/tests/gpu_matching_vs_cpu.rs`) |
| GPU `tsdf_extract_mesh` read back as many vertices as were counted, past the end of the buffer, when the mesh exceeded `max_triangles`; the last triangle that fits was never written | Reading the shader's atomic counter against the host readback | Limit the count to the buffer, `<=` in the shader, early return for 0 (`crates/hal/tests/tsdf_extract_mesh_surface.rs`) |
| `spatial_gpu::batch_radius_search` searched the 1024 nearest points only, so larger neighbourhoods were cut without an error | Reading the kernel for silent limits | Filter the whole cloud by radius, then sort (`crates/hal/tests/spatial_gpu_tests.rs`) |
| GPU Gaussian blur read 0 outside the image for every constant border, and GPU Sobel had no border argument at all | comparison with OpenCV 5.1 copyMakeBorder + filter | border mode and value passed to both shaders; `*_with_border` on `ComputeContext` |
| `stereo_match` ignored the requested method, so `SgmMatcher` returned one-pixel winner-take-all disparities whenever a GPU was present; even block sizes used one row and column too many on the GPU | reading the kernel, then a CPU/GPU comparison | `NotSupported` for semi-global matching; window of `block_size` samples; negative counts clamped to 0 |
| `compute_sift_descriptors` lacked the Gaussian weight and interpolation on the CPU, interpolated half a cell off on the GPU, and used a small window and reversed orientation bins on both | comparison with cv2.SIFT 5.1 | both follow `calcSIFTDescriptor` |

### cv-imgproc, cv-photo, cv-video

| Defect | Found by | Fix |
| --- | ---: | --- |
| `sobel_ex` / `scharr_ex` saturated the gradient to u8 before applying `scale` and `delta`, losing every negative gradient (36 of 63 pixels off for scale 0.25, delta 128), and used the first-derivative kernel for any order above 1 (39 of 63 pixels off for dx = 2) | comparison with `cv2.Sobel` / `cv2.Scharr` 4.13 | The transform is applied to the signed sum before the single rounding step, on CPU and GPU; kernels follow `getSobelKernels`; invalid orders return `InvalidInput`. `tests/sobel_scale_delta_opencv_parity.rs` |
| `tonemap_drago` clamped mapped values to 1 before dividing by their maximum, so radiances from 0.35 to 1.0 all came out as 1.0 | comparison with `cv2.createTonemapDrago` 4.13 | Mapped values are kept unclamped until normalisation. `crates/photo/tests/drago_opencv_parity.rs` |
| `inpaint_ns` seeded only the outermost layer of a hole; deeper masked pixels kept their damaged value, which diffused into the fill and stayed for good on the image edge (0.0 or 1.0 at the same pixel for a black or white hole) | filling the same hole with different content; `cv2.inpaint(..., INPAINT_NS)` 4.13 ignores it | The hole is seeded layer by layer from its rim, never reading a masked value. `crates/photo/tests/inpaint_ns_ignores_hole_content.rs` |
| The gray, RGB, depth and joint bilateral filters replaced a sigma `<= 0` by 1 where OpenCV returns a copy, and `joint_bilateral_filter` weighted guidance colour by the L2 distance where OpenCV uses L1 (1.602 instead of 1.370 on a two-pixel case) | `cv2.bilateralFilter` 4.13 for the sigmas; the closed-form L1 weight for the joint filter | All four return the input for a non-positive sigma; the joint filter shares the RGB filter's L1 table. `tests/bilateral_sigma_and_guidance.rs`, `tests/bilateral_gray_opencv_parity.rs` |
| `gaussian_blur_ctx` on a GPU runner ignored its border and replicated the edge; the default `Reflect101` was up to 37 grey levels off along the image edge | GPU against CPU border test | pass the border to the shader; `tests/gpu_filter_borders.rs` |
| `morphology_ctx` on a GPU runner ignored its border and replicated the edge | GPU against CPU border test | Only `Replicate` goes to the shader, every other border runs on the CPU |
| `remap` with an infinite map coordinate overflowed the index of the next pixel, and NaN gave 0 whatever the border | multi-channel tests | Clamp coordinates to a finite range before sampling, NaN to the low side as OpenCV does |
| `Mog2::new` accepted `detect_shadows` and ignored it, and colour frames were an error although the documentation promised a conversion | comparison with OpenCV | OpenCV's MOG2 algorithm in `cv-video` for shadows and colour frames |
| `sobel_gpu` had no border argument and replicated the edge | GPU against CPU border test | cv-hal's `sobel_with_border`; `tests/gpu_filter_borders.rs` |

### cv-features, cv-objdetect

| Defect | Found by | Fix |
| --- | ---: | --- |
| ORB suppressed FAST corners with a greedy 5-pixel radius and scored them with central differences over 3x3 | comparison with cv2.ORB 4.13 on one pyramid level | 3x3 non-maximum suppression on the FAST score and OpenCV's HarrisResponses |
| CPU ORB described every keypoint on the full-resolution image, with a 13-tap blur and truncated centroid rows, so descriptors were not scale invariant | matching warped photo pairs against cv2.ORB | describe on the level image, 7x7 sigma-2 blur, OpenCV's umax patch |
| The GPU ORB path sampled BRIEF from the unblurred level and kept border corners it documents as dropped | comparing GPU and CPU descriptors on the same keypoints | blur the level (7x7, sigma 2) first and drop border keypoints |
| AKAZE diffused with steps up to 2.4 (stable to 0.25), compared 0..255 responses with a 0..1 threshold, and always failed on a GPU | noise image against cv2.AKAZE_create, stability test, GPU run | FED steps, grey levels scaled by 1/255, image uploaded before the first blur |
| Sift::detect and compute failed on any machine with a GPU, and panicked on images with a side below 8 pixels | GPU parity test; sweep of tiny image sizes | host scale space runs on the CPU backend; the pyramid stops when an octave is empty |
| estimate_marker_pose refused whole-pixel corners, so detected markers generally could not be posed, and gave a wrong rotation for upside-down markers | posing rounded and detected corners against cv2.solvePnP | homography plus Levenberg-Marquardt shared with ChArUco; rotation vector taken from the quaternion |
| Haar feature sums at larger scales were compared with unscaled thresholds, and scale_factor <= 1 looped for ever | enlarged-image and flat-image tests | each rectangle sum is brought back to its trained area; scale_factor must exceed 1 |
| The range of a float image was guessed per pixel, so value 1 in a 0-to-255 image became white | comparing detect with detect_u8 on the same image | one decision per image from its brightest pixel |
| FLANN's ratio test kept 0/0 matches, and LineMatcher compared only the shared prefix of unequal descriptors | reading the code beside the already fixed brute-force matcher | reject when the second distance is 0; unequal lengths never match |
| SIFT returned 3 of the 109 keypoints cv2.SIFT finds on a textured crop: whole contrast threshold for candidates, no doubled octave, one orientation, descriptor read from the wrong layer without weighting or interpolation | comparison with cv2.SIFT 4.13 | OpenCV's steps throughout; `tests/sift_opencv_parity.rs` |

### cv-calib3d, cv-sfm

| Defect | Found by | Fix |
| --- | ---: | --- |
| Hand-eye and robot-world solves ignored that q and -q are one rotation; 50/200 noise-free problems with +-3.1 rad rotations were off by up to pi | comparison with cv2.calibrateHandEye 4.13 on random ground truth | match quaternion signs per motion pair; `tests/hand_eye_large_rotations.rs` |
| EPnP rejected any noisy input as a degenerate system: 0/100 poses at 0.5 px noise | comparison with cv2 SOLVEPNP_EPNP 4.13 | full EPnP null-space combination with Gauss-Newton, coplanar points through the planar DLT; `tests/epnp_noisy_input.rs` |
| P3P used absolute thresholds on object lengths: 0/200 poses at object scale 1e-3, and solve_pnp_ransac failed with it | scale sweep against cv2.solveP3P 4.13 | thresholds made relative to the object's size; `tests/p3p_object_units.rs` |
| `estimate_usac` took the local refit even when it scored worse; 6 to 11 of 50 fits returned a model up to 4 inliers worse than one already scored | review lead, then recording every score the scorer returned | keep the refit only when its score is lower; `tests/usac_local_refinement.rs` |
| `stereo_rectify_matrices` returned Ok with NaN matrices for 103/500 parallel rigs; `Rotation3::scaled_axis()` is NaN when the trace rounds above 3 | searching for the pattern already fixed in solve_pnp_refine, then cv2.stereoRectify | read the axis-angle through a unit quaternion; `tests/stereo_rectify_near_identity.rs` |
| SfM bundle adjustment read camera axis-angles through a rotation matrix: NaN near the identity (21/100 scenes not improved), axis lost at a half turn (0.088 rad error) | searching for the same `scaled_axis` pattern | read the pose's own unit quaternion; `tests/ba_near_identity_rotation.rs` |
| SGM gave out-of-image disparities zero cost, so columns within `max_disparity` of the left border held invented matches (1798 on a 160x60 pair) | random-texture pair compared with cv2.StereoSGBM 4.13 | columns that cannot test the whole range are NaN and paths start inside them; `tests/sgm_disparity_beyond_border.rs` |
| Every hand-eye and robot-world method ran one solver, whatever the selector said | comparison with each method of cv2.calibrateHandEye on noisy views | one solver per method; `tests/hand_eye_methods.rs` |
| Hand-eye motions about a single axis returned an arbitrary transform | exact views with parallel rotation axes | refuse motions with fewer than two axes; `tests/hand_eye_methods.rs` |
| SfM and localization compared SIFT descriptors with the Hamming distance: 0/8 views of a rendered orbit registered | rendered scene with known cameras | the distance follows `DescriptorKind`; `cv-sfm` `tests/rendered_scene.rs` |
| Maps of a wall had relative rotations wrong by up to 40 degrees: the 8-point solver has no unique answer on a plane, and the planar test could not fire | rendered wall with known cameras | `estimate_two_view_geometry`; `cv-sfm` `tests/rendered_scene.rs` |
| `PoseGraph::optimize` used wrong Jacobians and no damping, so it stopped above the minimum on loops that do not close, and one false loop bent the whole trajectory | comparison with SciPy on a ring that does not close | Levenberg-Marquardt with exact Jacobians, optional robust kernels; `tests/pose_graph_reference.rs` |
| `Slam` never recognised a place it had left, and mapped it twice | rendered lap with biased depth, 0.71 m of drift | loop closure, 0.18 m; `cv-slam` `tests/loop_closure.rs` |

### 3D: cv-3d, cv-pointcloud, cv-registration, cv-rendering

| Defect | Found by | Fix |
| --- | ---: | --- |
| `cv-3d` BVH slab test computed `0 * inf = NaN` for a ray in the plane of a box face, so 193 of 289 grid-aligned rays missed a plane | comparison with brute force and Open3D `RaycastingScene` | NaN-safe slab test with a rounding margin on the far bound; `tests/bvh_ray_on_box_face.rs` |
| `compute_normals_hybrid` and the GPU path of `compute_normals` had their own copy of the voxel kNN without the KD-tree fallback: 0 of 25 normals right on a sparse wall beside a dense floor, 25 of 25 on the CPU; NaN points were used as neighbours | comparing the normal paths with each other | one shared `map_nearest`; `tests/hybrid_normals_match_cpu.rs` |
| `TSDFVolume::extract_point_cloud` returned voxels with small values instead of zero crossings: 0 points for a wall at z = 1, 665 instead of 1685 for a tilted one, normals up to 103 degrees off at 8-voxel block borders | comparison with Open3D 0.20.0 | interpolated crossings and gradients across blocks from observed voxels only; `tests/tsdf_point_cloud.rs` |
| TSDF colour is a running mean in `u8` and each update truncated, so noise pulled it to the darkest value seen (90 for a 90/110 alternation) | reading `VoxelBlock::fuse`, confirmed by a 100-frame test | `.round()`; `colour_noise_averages_out_instead_of_darkening` |
| `depth <= 0.0` let NaN through in RGB-D odometry (`inlier_rmse` NaN, fitness above 1) and in `gpu::tsdf::integrate_depth` (voxels NaN for good) | probing with one NaN pixel | non-finite depth is handled as 0; `tests/non_finite_depth.rs` |
| `gpu::tsdf::integrate_depth` truncated the projection, reading a pixel up to one off and giving pixel 0 to voxels outside the image | comparison with `TSDFVolume` and the WGSL kernel, which round | `.round()`; `tests/tsdf_nearest_pixel.rs` |
| Point-to-plane ICP summed `J^T J` in f32 about the world origin (error 0.041 only fell to 0.019 at offset 500, with fitness 1.0) and detected only exactly singular systems, so a cloud above a tilted plane never moved; GPU and colored loops shared the second defect | sweeping the offset and the plane normal against the known transform | `SolveFrame`: f64, centred on the source, eigenvalue threshold; `tests/icp_conditioning.rs` |

### cv-core, cv-math, cv-optimize, cv-signal

| Defect | Found by | Fix |
| --- | ---: | --- |
| `rotated_iou` / `polygon_iou` clipped in absolute f32 coordinates and treated edges as parallel below an absolute `det < 1e-6`: IoU 0.328 instead of 0.535 for boxes of size 1e-3 | probe against shapely and `cv2.rotatedRectangleIntersection` over scales and offsets | rings taken relative to the first vertex in f64; crossings interpolated from signed edge distances, with no parallel threshold |
| `ring_signed_area` / `ring_centroid` summed over absolute coordinates: centroid 138 m off for a 1.3 m2 polygon at UTM coordinates, and a small ring's area wrong by 500 times | comparison with shapely at a map offset | sums taken relative to the first vertex, as GEOS does |
| `eigsh` dropped copies of repeated eigenvalues (diag(3,3,1), k=2 gave 3, 1), used an absolute breakdown test, and panicked on NaN (previously logged as read, not measured); `eigs_inverse_power` kept the all-ones start and gave 1 for a shift of 2.9 where 3 is nearest | probes with repeated spectra and scaled matrices against numpy | restart in the orthogonal complement with zero coupling; breakdown relative to the matrix norm; finite-input check; pseudo-random start |
| `minimize` without a gradient stepped by 1e-8*abs(x), so a start at 1e-10 had gradient 0 and came back unchanged with `converged = true` | probe with starts near 0 against `scipy.optimize.minimize` | SciPy's 3-point step, `eps^(1/3) * max(1, abs(x))` |
| `math::spatial::KDTree::new` sorted with `partial_cmp().unwrap_or(Equal)`: with NaN points it panicked, or built a tree that gave wrong neighbours for 176 of 200 queries | probe with NaN points against brute force | non-finite points stay out of the tree |
| `DnnNet::preprocess` made every image grey and copied the luma plane into all input channels, so an RGB model got a wrong picture and no error | comparison with `cv2.dnn.blobFromImage` | three-channel models get R, G and B, one-channel models get BT.601 luma, other channel counts are an error |

### cv-io, cv-runtime, cv-distributed, cv-plot, cv-eval

| Defect | Found by | Fix |
| --- | ---: | --- |
| `ExecutionGraph::build` had only read-after-write edges, so a node rewriting a buffer could run before the nodes still reading the old value, and a barrier (no edges) ran first | reading the topological sort, then a CPU-only pipeline that writes, reads, writes and reads one buffer | write-after-read and write-after-write edges; a barrier waits for every earlier node and blocks every later one |
| `UnifiedBuffer` drop, device switch and failed upload called `release_device`, which zeroes the process's whole budget on that device, so other live buffers became unreserved and the device could be overcommitted | reading the reservation accounting, then a test with an explicit reservation next to a failing upload | `release_device_memory(device, mb)` with the amount the buffer reserved; `used + needed` saturates |
| `Executor::install` and `spawn_batch` held the pool read lock while the job ran, so a nested call queued behind a resize that was waiting for that job | reading the lock order, then a stress test with a 20 s limit | the pool is an `Arc` cloned out of the lock; the new pool is built from a copy of the config before any write lock is taken |
| PCD `COUNT 0` indexed past an ASCII row and read as 0.0 in binary; huge `COUNT`s and two PLY vertex blocks overflowed; compressed PCD with `SIZE 0 0 0` looped over `POINTS` | reading the header arithmetic, then hostile headers in `parser_robustness` | the header check refuses them, both binary readers refuse a zero stride, and an out-of-record field is an error |
| ASCII STL parsing stopped at the first `endsolid`, silently dropping later solids and missing a truncated one | comparing with Open3D 0.20 on a two-solid file | keep reading, and require an `endsolid` for the last solid opened |
| `write_stl_ascii` and `write_stl_binary` normalised a zero cross product and wrote NaN normals | writing a collinear triangle and comparing with Open3D 0.20 | `try_normalize`, falling back to a zero normal |
| `cv-plot` pasted titles, labels and colours raw into SVG and HTML: `a < b & c` gave malformed XML and a label could add a `<script>` | reading the exporters and comparing with Matplotlib's SVG output | every caller string goes through `escape_markup` |
| The heartbeat thread slept a whole interval before checking its stop flag, and `Drop` joins it, so closing a coordinator blocked for up to that long | reading the shutdown path, then timing a stop with a 5 s interval (4.9 s) | `park_timeout` in the thread, `unpark` on stop |

### CPU and GPU disagreeing, found while merging the above

| Defect | Found by | Fix |
| --- | ---: | --- |
| The GPU TSDF shader kept both defects fixed on the CPU: the mean divided by the capped weight, and NaN depth (1.56 for 1.0 after 80 frames of a static wall) | `gpu_cpu_agreement.rs`, 80 frames on both backends | the CPU's rule in `tsdf_integrate.wgsl` |
| The GPU context's `nms_boxes`, `nms_rotated_boxes` and `nms_polygons` kept a NaN box and let it suppress a real one | the CPU test's inputs on the GPU | all use the CPU's `nms_order` |
| `bilateral_filter` in `cv-hal` smoothed with a sigma of 1 when a sigma was not positive | `cv2.bilateralFilter` 4.13 returns the input | returns a copy on both backends |
| `match_descriptors` read past the end when the train descriptors were narrower, and compared at wrong offsets for any width mismatch | mixed 16, 32 and 61-byte sets | `InvalidInput` on both backends |
| `pointcloud_transform` read rows of three values four at a time | a (1, 5, 3) cloud | `InvalidInput` on both backends |
| `cast_rays_mesh_ctx` with a GPU runner returned triangle 0 and barycentric weights (0, 0, 0) for every hit | comparison with `cast_ray_mesh` on a grid mesh | always uses the CPU BVH, which reports both |

### CubeCL kernels

| Defect | Found by | Fix |
| --- | ---: | --- |
| Every CubeCL kernel with a rank-2 or higher output was wrong on CUDA: `TensorHandle::empty` lets the runtime pad rows, the kernels write packed ones. wgpu never pads, which hid it. Padded inputs were misread on every runtime | running the kernel suite on CUDA: 19 of 40 tests failed | `cubecl_proto::empty` allocates packed and `cubecl_proto::packed` packs inputs; the suite runs on CUDA with `CUBECL_TEST_RUNTIME=cuda` |
| `sum`, `max`, `min` and `mean` of a vector returned a rank-0 tensor, which CubeCL 0.11.4 panics on reading and wgpu rejects | a reduction test on a plain vector | the result has shape `[1]` |
| Histogram, argmax and Morton codes were wrong for NaN and out-of-range values: converted to integers without clamping, and a leading NaN was never displaced | tests with NaN and outliers | clamp before converting, leave NaN out |
| Point-to-plane ICP added rows for points without a correspondence, against target 0 with a made-up normal | clouds with NaN and with points beyond `1e5` | such points get a zero row |

### Found while closing the gaps to OpenCV 5.1

| Defect | Found by | Fix |
| --- | ---: | --- |
| AprilTags with a single wrong cell were lost: the AprilTag dictionaries had a correction capacity of 0, copied from OpenCV 4.13, and `hamming` was always 0 | 453 damaged markers read by OpenCV 5.1 and here: 24 lost | capacities from the families' minimum distance, as in 5.1; `hamming` holds the count |
| `BlockMatcher::compute_gpu` ignored the metric and the uniqueness ratio, searched one disparity too few, and broke ties because the upload divides by 255 | GPU against CPU over all options | unsupported options go to the CPU; the full range; whole grey levels |
| Motion refinement in `estimate_two_view_geometry` held the denominator of the Sampson distance constant and stopped beside the minimum | comparison with a SciPy least-squares fit | the complete Jacobian |
| `orient_normals` spread the sign depth-first in search order and kept the arbitrary sign of the first point: up to 1604 of 2500 normals of a cube were on the wrong side | comparison with Open3D 0.20 and OpenCV 5.1 | a minimum spanning forest over `1 - abs(n_a . n_b)`, each part started at its highest point |
| `cv_3d::is_gpu_available` and `gpu_info` created and dropped a GPU device on every call | reading the code | both ask the global context |
| `draw_text` drew every character mirrored | parity review of the font's bit order | the lowest bit of a font row is the leftmost pixel |
| `warp_affine` with nearest interpolation took the upper pixel at exact halves, and `corner_subpix` summed as OpenCV 4.13 did | comparison with OpenCV 5.1 | halves to even; the sum of 5.x |
| `NativeFfmpegCapture` took every video for BT.601, so grey of a BT.709 clip was up to 26 levels off, and ignored a stored rotation | comparison with OpenCV 5.1 | a filter graph that knows the label and the rotation of each frame |
| `cargo test -p cv-videoio --features v4l2` could switch the webcam on unasked | a test run that most likely did | the test needs `CV_VIDEOIO_V4L2_DEVICE` |
| Two PCD memory probes failed in about 1 run of 30 | a full run on a busy machine | the waiting test's thread allocated its arena during the measurement; one test runs both now |
| `cv-math` failed the clippy step of CI on Rust 1.100 | running that step | the standard library's constants |

### Found by comparing the GPU with the CPU and with OpenCV 5.1

| Defect | Found by | Fix |
| --- | ---: | --- |
| RGB-D tracking on a GPU ended kilometres away after 20 frames. The dense refinement swapped the source and the target depth, passed a bare depth where the kernel read depths and normals, and inverted a singular matrix whenever a single plane was in view | the Python binding's rendered sequence on both devices | the arguments are in the order of the transform, the kernel takes a depth image, and the step is solved only in the directions that the pairs determine |
| `dense_icp_step` gave a different system on the CPU and the GPU. The GPU paired points outside the image with column or row 0 and ignored `max_angle`; the CPU compared the target normal with the view axis, which dropped floors and side walls | NumPy and Open3D on the same pair of depth images | one definition, held to 2e-5 of NumPy on both |
| `hough_circles` had a different rule on the CPU, in the WGSL shader and in `cv-imgproc`, and none was OpenCV's: 159, 5 and 0 circles on an image where `cv2.HoughCircles` finds 3. An edge pixel next to a NaN or infinite value voted for the first column or row | comparison with cv2 5.1.0 | one transform after `HoughCirclesGradient` for all paths, equal to cv2 bit for bit; a pixel next to a non-finite value is no edge |

### Found by reading core dumps

| Defect | Found by | Fix |
| --- | ---: | --- |
| A GPU program sometimes died with SIGSEGV or SIGABRT after its work was done. NVIDIA's driver compiles busy kernels again on a thread of its own, and its exit handler frees what that thread uses. The global device was never destroyed, which would have waited for it | a test that printed `ok` and then crashed; 15 of 18 exits at that moment go wrong | an exit handler destroys the devices first: 0 of 18, and 0 of 24 with CubeCL |

### Found by comparing registration with Open3D 0.20

| Defect | Found by | Fix |
| --- | ---: | --- |
| Feature RANSAC ended at a fitness of 0.02 to 0.28 where Open3D reaches 0.88 to 1.0. It sampled from the 1000 closest feature matches, and on 12000 points only 1 to 6 of those were right: flat areas look most alike | Open3D on the same clouds and features | samples come from all mutual matches, samples whose edges differ in length are dropped, and the points of the cloud decide |
| GNC returned the identity for clouds that start far apart. Its loss began at a fixed multiple of the maximum distance, so every pair had a weight of zero | matched pairs at 1, 50 and 5000 m | it starts from the least-squares fit, with the loss widened to the largest residual (Yang et al. 2020) |
| ICP returned the step with the highest fitness. When some points stay without a pair, that can be the first step, so the answer was the starting pose | Open3D on partly overlapping clouds | the last pose is returned, with its own metrics |

### Found by running SLAM on whole TUM sequences

| Defect | Found by | Fix |
| --- | ---: | --- |
| `Pose::new` did not normalise the quaternion it made from a matrix: one rounded to f32 gave a length of 1 ± 1e-7, and every trip from pose to matrix and back doubled the deviation. After some twenty bundle adjustments single keyframes were metres away | fr3/long_office_household with a window of 20 keyframes: ATE 46 cm, all of it from a few keyframes | the quaternion is normalised in `Pose::new`; `crates/core/tests/pose_stays_a_rotation.rs` |
| The tracker kept the 500 strongest corners, which bunched on a few objects, and searched the whole map with a ratio test as soon as one frame was missed: 26 % of fr1/desk and 59 % of fr1/room had no pose | `tum_slam` | evenly spread keypoints, a second search with a wider window, and the points of the last frame |
| Bundle adjustment trusted a depth image to 2 mm at 1 m, ten times better than the sensor | ATE rose when depth was used at more sightings | `Tracker::depth_noise`, growing with the square of the distance |
| Each time the loop search retrained its vocabulary it assigned every descriptor of every keyframe to a word twice, on one thread: a pause of up to 1 s | stage timers on fr1/room | assigned once, on several threads: 208 ms at worst |
| With one camera, new map points were accepted by their measured parallax. Over a baseline of 1 % of the depth, as in a fast turn, the points that pass are those that noise has moved too close, so the map shrank, in places a hundredfold | map depth over sensor depth for each keyframe of fr1/room | a point also needs enough parallax for the usual depth of the scene, and is triangulated from all of the last 20 keyframes that show it |
| A one-camera map started from the best of 500 unrefined five-point models, and in front of a wall from either of its two motions | direction error on synthetic pairs: 3.4 degrees in the median, 1.3 with refinement | `estimate_two_view_geometry`; no map starts from a turn or from an undecided plane |
| The tracker took the first pose on which 15 matches agreed. In a fast, blurred turn all right matches were outside the search window, and 15 of several hundred wrong ones agreed by accident | the first frame in which bad starts of fr1/desk leave the good ones | below 40 % agreement all searches are made, and the pose that sees clearly the most of the map wins |
| After a loop of a one-camera map, the pose graph believed the drifted path more than the loop, and the closing edge had the length unit of the old part | replay of 24 real loops of fr1/room; GTSAM on the same graph | the edges of the path weigh less, and the closing edge is in the unit of its own keyframe |
| A loop was accepted from a strip at the border of the image, or when only one direction supported it. Of such poses with 40 to 60 inliers, four of five were over 5 degrees off | true poses of all loops found on fr1/room | the inliers have to be spread, and both directions have to agree or one has to have half as many points again |

### Found by mapping TUM sequences with SfM

| Defect | Found by | Fix |
| --- | ---: | --- |
| Local bundle adjustment left out every camera outside its window, so nothing held the window to the rest of the map: scale and rotation jumped between neighbouring views | relative poses of fr1/desk against the ground truth | the other cameras that see the same landmarks take part and stay fixed |
| After each registration landmarks were triangulated anew from two views, which overwrote what the bundle adjustment had found | the same | landmarks keep their adjusted position and only gain observations |
| Observations that disagreed with the adjusted map stayed in it for good | the same | dropped after each adjustment; a landmark with fewer than two views left is removed |
| Seed pairs were ranked by how far the map might reach from them, which favoured neighbouring images with next to no baseline | the first pair of each run | ranked by good points times parallax |
| The next view was registered in the order it was found, even with a dozen landmarks of unknown depth to hold it: fr1/desk was wrong by 10 degrees after one such view | support per registration | the view with the most support, weighted by parallax, goes first |
| `tum_sfm` and `tum_benchmark` treated the images of TUM fr1 as free of distortion | fr1/desk registered 34 of 40 views, and 40 with the lens | `cv_calib3d::undistort_features` |
| Landmarks seen by only two views counted in full. Two rays nearly always meet somewhere, so wrong matches fit well and bent the map | fr1/room with 60 views 5 images apart: 20.8 cm, and 7.0 cm without their influence | they weigh a thousandth in the adjustment |
| A match between two landmarks that already existed was dropped, so one corner stayed in the map several times and loops corrected nothing | matches across the true loops of fr1/room | the tracks are merged if every observation fits |
| The first map that registered every view was kept, even a mirrored one | fr1/desk from image 250: 160 degrees off with all views registered | a map also has to agree with 90 % of the verified matches, or the next seed is tried |
| A view was placed by PnP alone, however few landmarks supported it | thousands of placements against the ground truth: with little support, up to half were grossly wrong | PnP and the verified pairs compete, and the pose with more landmarks and a larger share of agreeing matches wins |
| Two maps were joined on eight landmarks more than for any other scale, even if most landmarks disagreed | review: a synthetic pair of maps was joined at 1.6 times the right scale | 60 % of the landmarks have to agree if no image pair links the maps, and a join that contradicts the matches is undone |
| Maps that could not be joined to the best one were dropped without a word, among them one of ten views of fr1/room that is right to 1.4 cm | all partial maps against the ground truth | joined over a shared view by a vote on the scale, or returned in `Mapping::others` |
| `solve_pnp_ransac` compared mean errors and threw its own least-squares pose away: P3P fits its three points exactly. 57 of 100 times with 14 points, 84 of 100 with 8 | comparison with SciPy | compared by the squared error, which the refinement lowers |
| `estimate_two_view_geometry` refined only models that were the best so far, and stopped at a worse minimum in 40 % of forward motions | comparison with COLMAP | the ten best models are refined |

### Found by calibrating from Python

| Defect | Found by | Fix |
| --- | ---: | --- |
| `find_chessboard_corners` took the convex hull of everything that looked like an inner corner for the outline of the board, and one homography for its shape. One such thing elsewhere in the image, or a lens, and there was no board | OpenCV's sample photos `left01.jpg` to `left14.jpg`: 0 of 13 found. The tests drew a board on an empty background | the grid grows from corner to corner along edges that are dark on one side and bright on the other: 13 of 13, with OpenCV's corners after refinement |
| `Ransac`, `LMedS`, `Prosac` and `estimate_usac` drew other samples in every call, so the same data gave another essential matrix each time | review for the binding | a fixed seed, as in OpenCV |

### Found by matching stereo images from Python

| Defect | Found by | Fix |
| --- | ---: | --- |
| `SgmMatcher` compared 3x3 blocks by their brightness, gave whole pixels, and called every pixel a match, also what only one camera sees. 49 % of its disparities were off by more than one pixel, and 90 % when the exposure differed between the cameras | the Middlebury training set, next to `cv2.StereoSGBM`. The tests used one shifted image | rewritten: census cost, sub-pixel minimum, uniqueness, left-right check, speckle filter; `crates/calib3d/tests/sgm.rs` |
| `stereo_calibrate_planar` averaged the poses between two separately calibrated cameras | OpenCV's 13 sample pairs: reprojection error 0.245 pixels, `cv2.stereoCalibrate` 0.215 | one least-squares problem over both cameras; `crates/calib3d/tests/stereo_calibration.rs` |
| `BlockMatcher` marked a pixel without a match with -1, which is also a disparity when the range is negative | review for the binding | NaN, as `DisparityMap` documents |
| `stereo_rectify_matrices` and `fisheye_stereo_rectify` ignore the lenses, so the rectified images could show empty borders or cut the scene | review for the binding | `stereo_rectify` and `stereo_rectify_fisheye` |

## A crash after the last line of a program

Now and then a program that used an NVIDIA GPU dies with a segmentation fault
after it has finished: a test prints `ok` and the process then ends with signal 11.
Three test processes and one timing program did so in one evening of heavy use,
and 25 repeats of the test that failed last did not.

The core dumps (driver 620.85.02) place it in the driver. The main thread is in
`exit()`, running the driver's own shutdown function, while one of the driver's
background threads is still compiling a shader in `libnvidia-gpucomp.so`. No code
of this workspace is on either stack. It shows up more when the machine is busy,
because the compile then takes longer, and in programs that end shortly after they
create a pipeline. Results written before the exit are complete.

Since December 2026 the devices are destroyed at exit, which waits for the compiler
(`crates/hal/src/gpu/exit.rs`). The first version did so in an `atexit` handler, and
11 of 16 exits still crashed or hung when every kernel came from the driver's shader
cache: then the driver sets up its compiler in the background, after our handler was
registered, and frees those tables before it. Its test ran without the cache and
passed. Now a thread-local destructor of the main thread does it, which `exit` runs
before every handler: 0 of 84. The tests are not retried, since a retry would also
hide a crash of our own: read the dump (`coredumpctl info <pid>`) before blaming the
driver.

## Counted

| | |
| --- | ---: |
| Defects fixed | **180+** |
| Commits | 460+ |
| Tests | 1,824 (from 1,267) |
| Duplicate implementations removed | 12 |
