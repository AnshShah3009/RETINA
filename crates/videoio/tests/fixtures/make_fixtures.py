"""Make the clips of this folder with ffmpeg and print what OpenCV reads from them.

Run in this folder with OpenCV 5.1.0; ffmpeg n9.1 with libx264 made the
stored clips. The printed values are the literals in tests/encoded_video.rs.
"""
import subprocess
import cv2
import numpy as np

X264 = ["-c:v", "libx264", "-crf", "12", "-bf", "3", "-g", "6", "-bitexact"]



def ffmpeg(*args, stdin=None):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True, input=stdin)


def frames(count):
    """Smooth colours that all change from frame to frame."""
    y, x = np.mgrid[0:48, 0:64]
    pictures = [np.dstack([30 + 2 * x + 6 * i, 220 - 3 * y - 4 * i, 40 + x + y + 7 * i])
                for i in range(count)]
    return np.clip(pictures, 0, 255).astype(np.uint8).tobytes()


RAW = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "64x48", "-r", "30000/1001", "-i", "pipe:0"]

# Labelled BT.709, with B-frames.
ffmpeg(*RAW, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
       "-colorspace", "bt709", "-color_range", "tv", *X264, "bt709.mp4", stdin=frames(14))
# The first five frames at 40 ms, the rest at 120 ms, stored lying on the side.
ffmpeg(*RAW, "-vf", "settb=1/1000,setpts='if(lt(N,5),40*N,120*N-400)',format=yuv420p",
       "-fps_mode", "passthrough", "-enc_time_base", "1:1000", *X264, "lying.mp4",
       stdin=frames(10))
ffmpeg("-display_rotation", "90", "-i", "lying.mp4", "-c", "copy", "-bitexact",
       "variable_rate_rotated.mp4")
subprocess.run(["rm", "lying.mp4"], check=True)

print(cv2.__version__)
for name in ["bt709.mp4", "variable_rate_rotated.mp4"]:
    cap = cv2.VideoCapture(name, cv2.CAP_FFMPEG)
    print(name, *(cap.get(p) for p in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT,
                                       cv2.CAP_PROP_FPS, cv2.CAP_PROP_FRAME_COUNT)))
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = bgr[:, :, ::-1]
        h, w = rgb.shape[:2]
        points = [(4, 4), (w // 2, h // 2), (w - 5, h - 9), (w // 3, h - 4)]
        print(i, round(cap.get(cv2.CAP_PROP_POS_MSEC), 3),
              [rgb[y, x].tolist() for x, y in points],
              rgb.reshape(-1, 3).sum(0).tolist())
        i += 1
