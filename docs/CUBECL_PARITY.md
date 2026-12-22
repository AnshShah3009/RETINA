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
| `optical_flow_lk` | `lucas_kanade_flow` | CubeCL is dense and single-level |
| `icp_correspondences`, `icp_accumulate` | `icp_correspondences`, `icp_normal_equations` | same results, CubeCL faster |
| k-NN (`knn_bruteforce.wgsl`) | `knn` | same results, CubeCL faster; k up to 32, WGSL 128 |
| voxel grid, Morton codes | `voxel_coordinates`, `morton_codes` | no shared test |
| `pyramid_down` | `cubecl_geometry::pyramid_down` | same results and speed. `GaussianPyramidPlan` uses a different kernel |
| `cvt_color`, `threshold` | `cvt_color`, `threshold` | same results; CubeCL has the bits of the CPU backend |
| `morphology` | `morphology` | same results, CubeCL faster, 14 times for a 15x15 rectangle: WGSL has no separable path |
| `resize`, `resize_with` | `resize`, `resize_with` | same for linear. WGSL has no nearest filter and runs Lanczos for cubic |
| `warp`, `undistort` | `warp`, `warp_with`, `undistort` | same results and speed. WGSL has no `warp_with` |
| `remap` | `remap` | same results, CubeCL faster. WGSL has no Lanczos filter |
| `canny`, `hough_lines`, `hough_circles`, `match_template` | none | missing |
| `fast_detect`, `nms`, `nms_boxes`, ORB orientation and BRIEF | none | missing |
| `match_descriptors` | none | missing |
| `sift_extrema`, `compute_sift_descriptors`, `akaze_*` | none | missing |
| `stereo_match` | none | missing |
| Farneback and TV-L1 flow, `mog2_update` | none | missing |
| `tsdf_integrate`, `tsdf_raycast`, `tsdf_extract_mesh` | none | missing |
| `pointcloud_transform`, `pointcloud_normals` | none | missing |
| `spmv`, `triangulate_points`, radix sort, LBVH | none | missing |

Both sides keep the GPU usable for other programs with the same slice budget, see
[Sharing the GPU](ARCHITECTURE.md#sharing-the-gpu).

The functions of `cubecl_geometry` are called directly; `ComputeContext` does not
reach them.

Only in CubeCL: `matmul`, pooling, activations, depthwise and transposed
convolution, reductions along an axis, histogram, `argmax`, graph replay of the
Gaussian pyramid.
