"""Writes the model in colmap_rig/, in both forms, with pycolmap 4.2.1.

    python pycolmap_rig.py colmap_rig

Two cameras on one rig, two frames, three points that every image sees. The
numbers are checked by ../colmap_rigs.rs.
"""

import sys
from pathlib import Path

import numpy as np
import pycolmap

H = np.sqrt(0.5)
CAMERA = pycolmap.SensorType.CAMERA


def rigid(w, x, y, z, t):
    # pycolmap takes quaternions as x, y, z, w.
    return pycolmap.Rigid3d(pycolmap.Rotation3d(np.array([x, y, z, w])), np.array(t))


model = pycolmap.Reconstruction()
model.add_camera(
    pycolmap.Camera(
        camera_id=1, model="PINHOLE", width=640, height=480, params=[500, 510, 320, 240]
    )
)
model.add_camera(
    pycolmap.Camera(
        camera_id=2,
        model="OPENCV_FISHEYE",
        width=512,
        height=512,
        params=[190, 191, 255, 256, 0.01, -0.02, 0.003, -0.004],
    )
)

rig = pycolmap.Rig(rig_id=5)
rig.add_ref_sensor(pycolmap.sensor_t(CAMERA, 1))
# Camera 2 is turned by 90 degrees about y and sits at (0.5, 0, 0) of the rig.
sensor_from_rig = rigid(H, 0, H, 0, [0, 0, 0.5])
rig.add_sensor(pycolmap.sensor_t(CAMERA, 2), sensor_from_rig)
# A sensor whose place on the rig is not known.
rig.add_sensor(pycolmap.sensor_t(pycolmap.SensorType.IMU, 9), None)
model.add_rig(rig)

poses = {11: rigid(1, 0, 0, 0, [0, 0, 0]), 12: rigid(H, 0, 0, H, [1, 2, 3])}
images = {11: (21, 22), 12: (23, 24)}
for frame_id, rig_from_world in poses.items():
    frame = pycolmap.Frame(frame_id=frame_id, rig_id=5, rig_from_world=rig_from_world)
    for camera_id, image_id in zip((1, 2), images[frame_id]):
        frame.add_data_id(pycolmap.data_t(pycolmap.sensor_t(CAMERA, camera_id), image_id))
    model.add_frame(frame)

for frame_id, image_ids in images.items():
    for camera_id, image_id in zip((1, 2), image_ids):
        model.add_image(
            pycolmap.Image(
                image_id=image_id,
                camera_id=camera_id,
                frame_id=frame_id,
                name=f"cam{camera_id}/{frame_id}.png",
                points2D=pycolmap.Point2DList(
                    [pycolmap.Point2D(np.array([image_id + i, 0.5 * i])) for i in range(4)]
                ),
            )
        )

for i in range(3):
    track = pycolmap.Track()
    for image_id in (21, 22, 23, 24):
        track.add_element(image_id, i)
    model.add_point3D(np.array([i, -i, 4 + i]), track, np.array([10 * i, 20, 255], np.uint8))

out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
model.write_binary(out)
model.write_text(out)
