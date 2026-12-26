# CubeCL parity

The GPU kernels exist twice: hand-written WGSL on `develop`, and CubeCL on
`research/cubecl`. The two lines should offer the same operations, give the same
results and be about equally fast. This table tracks that. Update it whenever a
GPU kernel is added or changed on either side.

"Same" means that one test holds both to the same reference. Timings are in
[performance.md](performance.md#cubecl-against-hand-written-wgsl).

| Operation (`ComputeContext`) | CubeCL | State |
| --- | --- | --- |
| `bilateral_filter` | `bilateral_filter_opencv` | same results, CubeCL faster |
| `gaussian_blur` | `gaussian_blur_sigma` | same results, CubeCL faster |
| `sobel` | `sobel` | same results, CubeCL faster in batches |
| `subtract` | `sub` | same results |
| `convolve_2d` | `cubecl_geometry::convolve_2d` | same results, CubeCL faster |
| `optical_flow_lk` | `cubecl_volume::optical_flow_lk` | same results, CubeCL faster. `lucas_kanade_flow` is the dense, single-level variant |
| `icp_correspondences`, `icp_accumulate` | `icp_correspondences`, `icp_normal_equations` | same results, CubeCL faster |
| `dense_icp_step` | `cubecl_volume::dense_icp_step` | same results; 0.07 ms on CUDA and 0.16 ms on wgpu against 0.18 ms for 640x480. `cv-slam` calls the WGSL one |
| k-NN (`knn_bruteforce.wgsl`) | `knn` | same results, CubeCL faster; k up to 32, WGSL 128 |
| voxel grid, Morton codes | `cubecl_volume::voxel_downsample`, `voxel_coordinates`, `morton_codes` | CubeCL returns the mean of each voxel, as Open3D does; WGSL keeps one point of it |
| `pyramid_down` | `cubecl_geometry::pyramid_down` | same results and speed. `GaussianPyramidPlan` uses a different kernel |
| `cvt_color`, `threshold` | `cvt_color`, `threshold` | same results; CubeCL has the bits of the CPU backend |
| `morphology` | `morphology` | same results, CubeCL faster, 14 times for a 15x15 rectangle: WGSL has no separable path |
| `resize`, `resize_with` | `resize`, `resize_with` | same for linear. WGSL has no nearest filter and runs Lanczos for cubic |
| `warp`, `undistort` | `warp`, `warp_with`, `undistort` | same results and speed. WGSL has no `warp_with` |
| `remap` | `remap` | same results, CubeCL faster. WGSL has no Lanczos filter |
| `canny` | `canny` | same results, CubeCL about 14 times faster: WGSL floods the candidates on the host |
| `hough_lines` | `hough_lines` | same results, about level |
| `hough_circles` | `hough_circles` | same results, those of `cv2.HoughCircles` bit for bit, and about level: 1.3 ms on CUDA and 2 to 3 ms on wgpu against 1.7 ms at 1080p. `hough_circles_gradient` takes all parameters |
| `match_template` | `match_template` | same results, CubeCL faster |
| `fast_detect`, `extract_keypoints` | same names | same results, about level |
| `nms`, `nms_boxes` | same names | same results, CubeCL faster. WGSL takes at most 4096 boxes |
| ORB orientation and BRIEF | `orb_orientations`, `orb_descriptors` | CubeCL has the bits of the CPU backend; on wgpu it is up to 40 % slower than WGSL |
| `match_descriptors` | `match_descriptors`, `match_descriptors_l2` | same results, CubeCL faster. WGSL has no matcher for float descriptors |
| `sift_extrema`, `compute_sift_descriptors` | `sift_extrema`, `sift_descriptors` | same results, CubeCL faster, 80 times for large scales |
| `stereo_match` | `stereo_match` | block matching only on the CubeCL side, 9 times faster there |
| `stereo_sgm` | `cubecl_stereo_sgm::stereo_sgm` | same bits as WGSL and the CPU; 7.3 ms on CUDA and 10.8 ms on wgpu against 10.0 ms for 1280x720 with 128 disparities |
| RGB-D odometry (`odometry::compute_odometry`) | `cubecl_volume::rgbd_odometry` | same results; 4.1 ms on CUDA and 4.5 ms on wgpu against 7.1 ms for 640x480. `cv-3d` calls the WGSL one |
| `akaze_*` | none | missing |
| Farneback flow | `cubecl_volume::farneback` | CubeCL within 2e-5 px of OpenCV, WGSL within 9e-3; CubeCL 2 to 4 times faster |
| TV-L1 flow | `cubecl_volume::tvl1_optical_flow` | CubeCL has OpenCV's border and pyramid steps, WGSL does not; CubeCL 2 to 3 times faster |
| `mog2_update` | `cubecl_volume::mog2_update` | same results, CubeCL as fast or faster |
| `tsdf_integrate`, `tsdf_raycast`, `tsdf_extract_mesh` | same names in `cubecl_volume` | same results, integration faster in CubeCL, the others level. CubeCL returns the triangles in the order of the CPU backend |
| `pointcloud_transform`, `pointcloud_normals` | same names in `cubecl_volume` | same results, CubeCL faster |
| `spmv` | `cubecl_volume::spmv` | same results and speed |
| radix sort | `cubecl_volume::radix_sort_u32`, `radix_sort_key_value_u32` | same results |
| `triangulate_points` | `cubecl_volume::triangulate_points` | WGSL has none and returns `NotSupported` |
| LBVH | none | missing |

Both sides keep the GPU usable for other programs with the same slice budget, see
[Sharing the GPU](ARCHITECTURE.md#sharing-the-gpu).

The functions of `cubecl_geometry`, `cubecl_features` and `cubecl_volume` are
called directly; `ComputeContext` does not reach them. Names without a module are
in `cubecl_advanced`, `cubecl_geometry` or `cubecl_features`.

Only in CubeCL: `matmul`, pooling, activations, depthwise and transposed
convolution, reductions along an axis, histogram, `argmax`, graph replay of the
Gaussian pyramid.
