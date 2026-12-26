# Python examples

Install the package first: see [docs/PYTHON.md](../docs/PYTHON.md). Every example makes its
own input, prints what it found and ends after a few seconds.

| File | Shows |
|---|---|
| `inspect_parts.py` | threshold, connected components and contours to measure parts in an image |
| `match_images.py` | ORB keypoints and descriptors, matching with ratio test and cross-check |
| `calibrate_camera.py` | camera matrix and lens from images of a chessboard |
| `find_markers.py` | a ChArUco board for calibration, poses of AprilTags, QR codes |
| `stereo_depth.py` | two cameras: calibration, rectification, disparities and depth |
| `map_images.py` | SIFT and structure from motion: camera positions and points from images alone |
| `align_scans.py` | voxel grid, normals, FPFH, global registration and ICP |
| `fuse_depth.py` | `TSDFVolume`: from depth images to a colored mesh |
| `share_gpu.py` | choosing a device, and reserving GPU memory across processes |
| `benchmark.py` | timings against OpenCV and Open3D, when they are installed |
