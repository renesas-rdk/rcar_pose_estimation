# `rcar_pose_estimation`

ROS2 application package for the Renesas R-Car V4H. Provides two
detector -> hand-landmark cascades, each driven through
`rcar_model::start_graph` as a single in-process graph that republishes
bounding boxes, 21-point hand landmarks, and per-stage timing.

| Executable                                    | Cascade                                            | Default `cascade_model_type`               |
|-----------------------------------------------|----------------------------------------------------|--------------------------------------------|
| `yolox_mediapipe_pose_estimation`             | YOLOX detector -> MediaPipe hand landmark          | `yolox_mediapipe_cascade`                  |
| `mediapipe_detector_landmark_pose_estimation` | MediaPipe palm detector -> MediaPipe hand landmark | `mediapipe_hand_detector_landmark_cascade` |

Both nodes take a single camera image, run the detector on one DSP lane,
crop the detected hand from the *same* frame, and feed the landmark stage
on a second DSP lane - all inside one `exec_config.json`. The
MediaPipe-detector cascade additionally builds a rotated, 2.5x-scaled hand
ROI (wrist -> middle-MCP aligned) before the landmark stage, matching
MediaPipe's reference pre-processing.

## Build

```bash
cross-colcon-build --packages-up-to rcar_pose_estimation
```

## Topics

Each node subscribes to one image topic and publishes per-stage outputs.
Publisher/subscriber names are relative; the shipped launch files remap
them into a `/pose_estimation/<topic>` namespace.

### `yolox_mediapipe_pose_estimation`

| Topic                          | Direction | Type                                  |
|--------------------------------|-----------|---------------------------------------|
| `image_raw`                    | sub       | `sensor_msgs/msg/Image`               |
| `bounding_box`                 | pub       | `geometry_msgs/msg/PoseArray`         |
| `hand_landmarks`               | pub       | `geometry_msgs/msg/PoseArray`         |
| `inference_timing_yolox`       | pub       | `diagnostic_msgs/msg/DiagnosticStatus`|
| `inference_timing_mediapipe`   | pub       | `diagnostic_msgs/msg/DiagnosticStatus`|

### `mediapipe_detector_landmark_pose_estimation`

| Topic                          | Direction | Type                                  |
|--------------------------------|-----------|---------------------------------------|
| `image_raw`                    | sub       | `sensor_msgs/msg/Image`               |
| `bounding_box`                 | pub       | `geometry_msgs/msg/PoseArray`         |
| `palm_keypoints`               | pub       | `geometry_msgs/msg/PoseArray`         |
| `palm_roi`                     | pub       | `geometry_msgs/msg/PoseArray`         |
| `hand_landmarks`               | pub       | `geometry_msgs/msg/PoseArray`         |
| `inference_timing_detector`    | pub       | `diagnostic_msgs/msg/DiagnosticStatus`|
| `inference_timing_mediapipe`   | pub       | `diagnostic_msgs/msg/DiagnosticStatus`|

`bounding_box` is the detections encoded via
`renesas_model_utils::UtilsROS::encode_bounding_box_to_poses`;
`hand_landmarks` carries the 21 hand keypoints; `palm_keypoints` the 7
palm keypoints per detection; `palm_roi` the 4 rotated-ROI corners
(TL, BL, TR, BR) per detection.

## Parameters

### `yolox_mediapipe_pose_estimation`

- `cascade_model_type`     (string, default `yolox_mediapipe_cascade`) - key into `models_config.yaml`
- `confidence_threshold`   (double, default `0.4`) - YOLOX detection confidence
- `iou_threshold`          (double, default `0.45`) - YOLOX NMS IoU
- `presence_threshold`     (double, default `0.5`) - MediaPipe landmark confidence gate (applied inside the TVM DSP stage)
- `processing_queue_size`  (int, default `1`) - drop-oldest depth on the YOLOX `TaggedFrameSource` and the image subscription QoS history
- `mediapipe_queue_depth`  (int, default `8`) - drop-oldest depth on the bbox-crop queue feeding the landmark lane
- `smoothing_enabled`      (bool, default `true`) - EMA-smooth landmarks across frames
- `smoothing_factor`       (double, default `0.7`) - EMA weight (0-1, higher = more smoothing)

### `mediapipe_detector_landmark_pose_estimation`

- `cascade_model_type`     (string, default `mediapipe_hand_detector_landmark_cascade`) - key into `models_config.yaml`
- `confidence_threshold`   (double, default `0.5`) - palm-detector pre-NMS sigmoid score threshold
- `iou_threshold`          (double, default `0.3`) - palm-detector NMS IoU
- `presence_threshold`     (double, default `0.5`) - MediaPipe landmark confidence gate
- `processing_queue_size`  (int, default `1`) - drop-oldest depth on the detector `TaggedFrameSource` and the image subscription QoS history
- `landmark_queue_depth`   (int, default `8`) - drop-oldest depth on the ROI-crop queue feeding the landmark lane
- `smoothing_enabled`      (bool, default `true`) - EMA-smooth landmarks across frames
- `smoothing_factor`       (double, default `0.7`) - EMA weight (0-1, higher = more smoothing)

## Launch

```bash
# YOLOX -> MediaPipe cascade
ros2 launch rcar_pose_estimation static_yolox_mediapipe.launch.py   # static image
ros2 launch rcar_pose_estimation camera_yolox_mediapipe.launch.py   # live camera

# MediaPipe palm-detector -> MediaPipe landmark cascade
ros2 launch rcar_pose_estimation static_mediapipe_cascade.launch.py  # static image
ros2 launch rcar_pose_estimation camera_mediapipe_cascade.launch.py  # live camera
```

Each launch brings up the image source (`image_publisher` on the bundled
`config/test/hand.jpg` for static, `v4l2_camera` for camera - the camera
launches take a `video_device` arg, default `/dev/video0`), the cascade
node, Foxglove visualizers (bbox + 21-point hand skeleton), per-stage
timing overlays, and a `foxglove_bridge` on port 8765.

## Models

Cascade configs live in `config/models/models_config.yaml`, keyed by
`cascade_model_type`. Each entry points at an `exec_config.json` whose
`models` section names the stages the node's `make_model` factory
dispatches on (`yolox` / `mediapipe_det` / `mediapipe_dsp`). Stage names
are read from the JSON at startup - do not declare them in the YAML.

## Implementation notes

- **One graph per node process.** Each node serializes inference through a
  single `rcar_model::GraphHandle`; both cascade stages are co-located in
  one `exec_config.json` rather than split across multiple handles, which
  sidesteps the process-global `GraphContext` race two handles in one
  process would hit.
- **Cascade parallelism comes from cross-DSP-core artifacts.** The
  exec_config schedules the detector and landmark stages as parallel OSAL
  workers, but real hardware concurrency requires each model's `.so` to
  target a **different** physical DSP core (affinity is baked in at TVM
  compile time). The shipped configs pair the detector on DSP1
  (`model_dsp1.so`) with the landmark model on DSP0 (`model_dsp0.so`);
  edit the cascade's `models.<name>.file` paths to swap variants. Two
  `.so`s targeting the same DSP core surface as a `__tvm_dev_mblob`
  collision crash.
- **Tag-in-source pairing.** Both lanes use `TaggedFrameSource`, so the
  bbox/header (and, for the MediaPipe cascade, the inverse affine of the
  rotated crop) carried alongside each input is recovered on the same
  drop-oldest path the inference output follows - no side-channel FIFO.
- **Landmark smoothing.** Landmarks are lifted into source-image space and
  EMA-blended with the previous frame (`smoothing_factor`); the anchor
  resets when the hand is lost or landmark presence drops below threshold.
```

