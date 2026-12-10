// ********************************************************************************************************************
// Copyright [2026] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
//
// The contents of this file (the "contents") are proprietary and confidential to Renesas Electronics Corporation
// and/or its licensors ("Renesas") and subject to statutory and contractual protections.
//
// Unless otherwise expressly agreed in writing between Renesas and you: 1) you may not use, copy, modify, distribute,
// display, or perform the contents; 2) you may not use any name or mark of Renesas for advertising or publicity
// purposes or in connection with your use of the contents; 3) RENESAS MAKES NO WARRANTY OR REPRESENTATIONS ABOUT THE
// SUITABILITY OF THE CONTENTS FOR ANY PURPOSE; THE CONTENTS ARE PROVIDED "AS IS" WITHOUT ANY EXPRESS OR IMPLIED
// WARRANTY, INCLUDING THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND
// NON-INFRINGEMENT; AND 4) RENESAS SHALL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, OR CONSEQUENTIAL DAMAGES,
// INCLUDING DAMAGES RESULTING FROM LOSS OF USE, DATA, OR PROJECTS, WHETHER IN AN ACTION OF CONTRACT OR TORT, ARISING
// OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE CONTENTS. Third-party contents included in this file may
// be subject to different terms.
// ********************************************************************************************************************
#pragma once

#include <cstddef>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <chrono>
#include <memory>
#include <mutex>
#include <opencv2/core.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <string>
#include <vector>

#include "rcar_model/frame_source.hpp"
#include "rcar_model/graph_runner.hpp"
#include "rcar_model/model_input.hpp"
#include "rcar_model/model_result.hpp"
#include "renesas_model_utils_ros2/model_utils.hpp"
#include "rcar_yolox/yolox_model.hpp"

namespace rcar_pose_estimation
{

// YOLOX lane: each input remembers the source frame so on_yolox_result
// crops from the *exact* image YOLOX ran on, not the latest snapshot.
struct YoloxTag
{
  cv::Mat source_image;
  std_msgs::msg::Header header;
};

// MediaPipe lane: each crop carries its source-frame bbox + header so
// on_mediapipe_result can offset keypoints into source-frame space
// without a side-channel FIFO that desyncs on drops.
struct MediapipeTag
{
  cv::Rect source_bbox;
  std_msgs::msg::Header header;
  // Set when the input is a rotated square patch instead of an axis-aligned crop: keypoints are
  // then mapped back to the source frame with patch_to_image instead of the bbox offset.
  bool rotated{false};
  cv::Matx23f patch_to_image;
  // The patch came from following the hand's previous landmarks, not from a YOLOX detection.
  bool tracked{false};
  cv::Size frame_size;
};

// Square region of the camera image that is cropped, rotated and handed to the landmark model.
struct HandRoi
{
  cv::Point2f center;  // image pixels
  float side{0.0f};    // image pixels
  cv::Point2f up{0.0f, -1.0f};  // unit vector: image direction that becomes "up" in the crop
};

// YOLOX -> MediaPipe hand-landmark cascade in a single ROS 2 node.
//
// The cascade runs as **two parallel lanes inside ONE exec_config**
// (mirrors the existing yolov5 4-lane pattern). One GraphHandle owns:
//   lane 0 - in0 -> yolox              (YOLOX 640×640, TVM) -> out0[0..2]
//   lane 1 - in1 -> mediapipe_landmark (MediaPipe 224×224, single TVM model)
//                                      -> out1[0..3]  (landmarks, confidence,
//                                                      handedness, world_landmarks)
// The landmark stage is one unified TVM model that owns both the 224×224
// backbone and the dense+sigmoid decoder - there is no separate ONNX IDF
// stage (see rcar_mediapipe_hand for the postprocess details).
//
// Splitting into two GraphHandles fails: rcar_model's GraphContext is
// process-global (thread_local doesn't help because vendored execute()
// spawns OSAL threads that don't inherit it). Co-locating both stages
// in one exec_config is the supported pattern.
class YoloxMediapipeCascade : public rclcpp::Node
{
public:
  YoloxMediapipeCascade();
  ~YoloxMediapipeCascade() override;

private:
  void start_graph();
  void on_image(sensor_msgs::msg::Image::ConstSharedPtr msg);
  void on_yolox_result(std::unique_ptr<rcar_model::ModelResult> r);
  void on_mediapipe_result(std::unique_ptr<rcar_model::ModelResult> r);

  // Warps `roi` out of `frame` into a square patch and queues it on the MediaPipe lane.
  bool push_roi_patch(
    const cv::Mat & frame, const HandRoi & roi, const std_msgs::msg::Header & header,
    bool tracked);

  geometry_msgs::msg::PoseArray to_bbox_pose_array(
    const std::vector<rcar_yolox::YOLOXDetection> & dets,
    const std_msgs::msg::Header & header) const;

  // params
  std::string cascade_model_type_;
  std::string yolox_class_;  // single-class label for hand bboxes
  float presence_threshold_{0.5f};
  std::size_t mediapipe_queue_depth_{8};

  // EMA smoothing across consecutive landmark frames (single-hand pattern;
  // matches the rzv reference). Applied in source-frame space *after* the
  // bbox offset, so jitter from both keypoint and bbox motion is filtered.
  bool smoothing_enabled_{true};
  double smoothing_factor_{0.7};
  std::vector<rcar_model::KeyPoint> prev_landmarks_;

  // Hand tracking: after a landmark result with the hand present, the next frame's landmark
  // input is a tight square around those landmarks, rotated so the fingers point up, and YOLOX
  // is skipped until the hand is lost. The landmark model only copes with a hand that fills its
  // input with the fingers roughly up, which a YOLOX box of a tilted or close hand does not give.
  bool roi_tracking_enabled_{false};
  // Square side relative to the larger YOLOX box side when (re)acquiring the hand.
  double bbox_expansion_scale_{1.0};
  std::mutex tracking_mutex_;  // image callback and graph result threads share the state below
  HandRoi tracked_roi_;
  bool tracked_roi_valid_{false};
  // One tracked patch is in flight at a time so the landmark lane never queues stale frames.
  bool tracking_in_flight_{false};
  std::chrono::steady_clock::time_point tracking_pushed_at_;
  // Counts detections the landmark model rejected; selects the next crop orientation to try.
  unsigned int acquisition_attempt_{0};

  renesas_model_utils::V4HModelConfig cfg_;

  // ROS I/O
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr bbox_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr keypoint_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticStatus>::SharedPtr timing_pub_yolox_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticStatus>::SharedPtr timing_pub_mediapipe_;

  std::shared_ptr<rcar_model::TaggedFrameSource<YoloxTag>> yolox_frame_source_;
  std::shared_ptr<rcar_model::TaggedFrameSource<MediapipeTag>> mediapipe_frame_source_;
  std::unique_ptr<rcar_model::GraphHandle> graph_;
};

}  // namespace rcar_pose_estimation
