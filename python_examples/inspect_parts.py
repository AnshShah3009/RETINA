"""Find the parts in an image and measure them."""

import numpy as np
from cv_native import imgproc


def make_image():
    """A noisy picture of three bright parts on a dark table."""
    y, x = np.mgrid[:240, :320]
    image = np.full((240, 320), 40.0)
    image[40:90, 30:130] = 200
    image[(x - 230) ** 2 + (y - 80) ** 2 < 35**2] = 180
    image[np.abs(x - 160) + np.abs(y - 180) < 40] = 220
    return np.uint8(np.clip(image + np.random.default_rng(0).normal(0, 12, image.shape), 0, 255))


def main():
    image = make_image()
    smooth = imgproc.gaussian_blur(image, (5, 5), 1.2)
    level, mask = imgproc.threshold_otsu(smooth)
    mask = imgproc.morphology_ex(mask, "open")
    print(f"Otsu's threshold is {level}")

    _, stats, centroids = imgproc.connected_components(mask)
    for row, (x, y) in zip(stats[1:], centroids[1:], strict=True):
        left, top, width, height, area = row
        print(f"part at ({x:.0f}, {y:.0f}): {width} x {height} pixels, area {area}")
        assert mask[top : top + height, left : left + width].any()

    contours, _ = imgproc.find_contours(mask)
    for contour in contours:
        corners = imgproc.approx_poly_dp(contour, 0.03 * imgproc.arc_length(contour))
        moments = imgproc.moments(contour)
        roundness = 4 * np.pi * moments["m00"] / imgproc.arc_length(contour) ** 2
        print(f"outline with {len(corners)} corners, roundness {roundness:.2f}")


if __name__ == "__main__":
    main()
