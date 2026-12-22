"""Reference values of tests/alpha_opencv_parity.rs, OpenCV 5.1."""
import cv2
import numpy as np

from generate_color import checksum, noise

W, H = 127, 65
OPS = "Clear Source Dest Over DestOver In DestIn Out DestOut Atop DestAtop Xor Plus".split()


def codes():
    """Every colour byte with every alpha."""
    v, a = np.meshgrid(np.arange(256), np.arange(256))
    return np.stack([v, 255 - v, v ^ 85, a], -1).astype(np.uint8)


def main():
    pixels = noise(W * H * 8)
    overlay = pixels[: W * H * 4].reshape(H, W, 4)
    background = pixels[W * H * 4 :].reshape(H, W, 4)
    opaque = background.reshape(-1)[: W * H * 3].reshape(H, W, 3)
    print("// operator; 4 channels, 4 premultiplied, 3, 3 premultiplied")
    for value, name in enumerate(OPS):
        row = [
            checksum(cv2.alphaComposite(overlay, b, op=value, premultiplied=p))
            for b in (background, opaque)
            for p in (False, True)
        ]
        print(f"    (AlphaOperator::{name}, {row}),")
    print("// premultiply, unpremultiply")
    print(checksum(cv2.cvtColor(codes(), cv2.COLOR_RGBA2mRGBA)), end=", ")
    print(checksum(cv2.cvtColor(codes(), cv2.COLOR_mRGBA2RGBA)))


main()
