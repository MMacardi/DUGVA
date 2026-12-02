# Dataset asset licensing

The original mesh and texture generation code in `src/dataset_generator/scene.py`
produces the car, asphalt, ground and facade assets locally from a fixed seed.
These generated assets are dedicated to the public domain under CC0 1.0:
https://creativecommons.org/publicdomain/zero/1.0/
No attribution is required. They do not incorporate the cached Prius asset.

The UAV uses the locally installed PX4 x500 and mono_cam models. Their source,
version and license are recorded in each dataset's assets manifest. Preserve
the installed PX4 BSD-3-Clause LICENSE when redistributing those models.
The generator references the installed models rather than distributing them.

The car is stylized, with a mesh body, tapered dark cabin and wheels. It is not
photorealistic. Its wheels do not rotate. Target movement is kinematic and is
not a test of vehicle dynamics. Detector performance must be measured; low
polygon count and a plausible silhouette do not imply pretrained YOLO recall.
